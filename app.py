import os
import cv2
from flask import Flask, render_template, Response, request, redirect, url_for
from werkzeug.utils import secure_filename
from vision_pipeline import AdasPipeline

# Initialize Flask App
app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'webm'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 150 * 1024 * 1024  # 150 MB upload limit

# Ensure necessary directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Checks if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- NEW: Routes for Home and Features pages ---
@app.route('/')
@app.route('/home')
def home():
    """Renders the main home page."""
    return render_template('home.html')

@app.route('/features')
def features():
    """Renders the features page."""
    return render_template('features.html')

# --- UPDATED: Route for the main application (upload/camera) ---
@app.route('/app', methods=['GET', 'POST'])
def launch_app():
    """Handles file uploads and renders the main app page."""
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            # Save the file before processing
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)
            return redirect(url_for('stream_page', source_type='file', source_name=filename))
    return render_template('app.html')

def generate_frames(source_type, source_name):
    """
    Generator function to process video/camera, yield frames, and save output.
    """
    # Determine the input source based on the route
    input_source = 0 if source_type == 'camera' else os.path.join(app.config['UPLOAD_FOLDER'], source_name)
    output_video_path = None
    
    if source_type == 'file':
        output_video_name = f"processed_{source_name}"
        output_video_path = os.path.join(app.config['OUTPUT_FOLDER'], output_video_name)

    # Initialize the ADAS pipeline
    try:
        pipeline = AdasPipeline(input_source, output_video_path)
        
        for processed_frame in pipeline.run():
            if processed_frame is None: break
            
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret: continue
            
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        pipeline.release()
        if output_video_path:
            print(f"Processing complete. Output saved to {output_video_path}")
    except Exception as e:
        print(f"An error occurred in the pipeline: {e}")

@app.route('/stream/<source_type>/<source_name>')
def stream_page(source_type, source_name):
    """Renders the page that will display the video stream."""
    return render_template('stream.html', source_type=source_type, source_name=source_name)

@app.route('/video_feed/<source_type>/<source_name>')
def video_feed(source_type, source_name):
    """The video feed route that streams processed frames from a file or camera."""
    return Response(generate_frames(source_type, source_name),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
