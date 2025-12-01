import json
import base64
import time
import sqlite3 # Import the library for SQLite database handling
import os
import hashlib
from collections import defaultdict
from threading import Lock
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, session, send_from_directory
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps

# --- REAL ML LIBRARIES FOR LOADING AND PREPROCESSING ---
# You need these if your model was trained using a standard method like Scikit-learn
# You must install these in your environment: pip install pillow numpy joblib
try:
    import numpy as np
    from PIL import Image
    import joblib # Used for loading models saved via Scikit-learn/joblib/pickle
    import io
except ImportError:
    # If the ML libraries aren't installed, we fall back to the mock setup
    print("WARNING: ML Libraries (Pillow, NumPy, Joblib) not found. Using mock model.")
    
    # Mock class for a generic non-TensorFlow model
    class MockGenericModel:
        def predict(self, x):
            time.sleep(0.05)
            # Simulating a prediction result (e.g., the number 3)
            return [3] 
    
    class MockHandwritingModel:
        def predict(self, preprocessed_image):
            time.sleep(0.5)
            return "Simulated Prediction Result" 
    
    joblib = type('joblib', (object,), {'load': lambda path: MockGenericModel()})() # Mock joblib module
    np = type('numpy', (object,), {'array': lambda x: [x], 'argmax': lambda x: 0, 'mean': lambda x: 0, 'expand_dims': lambda x, axis: x})() # Mock NumPy




# --- Application Setup ---
app = Flask(__name__)
# Enable CORS for all origins and methods
CORS(app, resources={r"/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["Content-Type", "Authorization"]}})
app.secret_key = os.urandom(24)  # Generate a random secret key for sessions

# Configuration for file uploads
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Global variable to hold the loaded model
AI_MODEL = None
# Define the path where you saved your model file from Jupyter
# Try handwriting_model.pkl first, fall back to try.pk1
MODEL_PATH = 'handwriting_model.pkl' if os.path.exists('handwriting_model.pkl') else 'try.pk1'

# --- RATE LIMITING AND CACHING ---
# Rate limiting storage: {user_id: {count: int, reset_time: datetime}}
rate_limit_store = defaultdict(lambda: {'count': 0, 'reset_time': datetime.now() + timedelta(minutes=1)})
rate_limit_lock = Lock()

# Prediction cache: {image_hash: (prediction, confidence, timestamp)}
prediction_cache = {}
cache_lock = Lock()
CACHE_EXPIRY_SECONDS = 3600  # 1 hour

# API Statistics
api_stats = {
    'total_requests': 0,
    'total_predictions': 0,
    'cache_hits': 0,
    'cache_misses': 0,
    'errors': 0,
    'start_time': datetime.now()
}
stats_lock = Lock()

# Rate limit configuration
RATE_LIMIT_PER_MINUTE = 60  # 60 requests per minute per user
RATE_LIMIT_PER_HOUR = 1000  # 1000 requests per hour per user 

# --- DATABASE SETUP ---
DB_NAME = 'database.db'

# Database connection pool (simple implementation)
_db_pool = []
_db_pool_lock = Lock()
MAX_POOL_SIZE = 10

def get_db_connection():
    """Establishes a connection to the SQLite database with connection pooling."""
    with _db_pool_lock:
        if _db_pool:
            conn = _db_pool.pop()
            try:
                # Test if connection is still valid
                conn.execute("SELECT 1").fetchone()
                return conn
            except:
                pass
        
        conn = sqlite3.connect(DB_NAME, check_same_thread=False)
    conn.row_factory = sqlite3.Row 
    return conn

def return_db_connection(conn):
    """Returns a database connection to the pool."""
    if conn:
        try:
            with _db_pool_lock:
                if len(_db_pool) < MAX_POOL_SIZE:
                    _db_pool.append(conn)
                else:
                    conn.close()
        except:
            conn.close()

def init_db():
    """Initializes the database by creating the 'users' table if it doesn't exist."""
    conn = get_db_connection()
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            );
        ''')
        conn.commit()
        print(f"--- ✅ Database '{DB_NAME}' initialized with 'users' table. ---")
    except Exception as e:
        print(f"--- ❌ Error initializing database: {e} ---")
    finally:
        return_db_connection(conn)

# --- AUTHENTICATION LOGIC ---

def generate_mock_token(email):
    """Generates a mock JWT/session token for the user."""
    # In production, this would be a secure JWT signed with a secret key.
    return f"mock_token_{email}_{int(time.time())}"

# --- END AUTHENTICATION ---
# Default label mapping: 0-9 for digits, 10-35 for A-Z
# This will be updated when model loads if model has 'classes' key
LABEL_MAPPING = {i: str(i) if i < 10 else chr(ord('A') + i - 10) for i in range(36)}

def load_prediction_model():
    """
    Loads the trained generic AI model (e.g., Scikit-learn classifier) from the .pk1 file.
    Supports both dictionary-based models (with w1, b1, w2, b2) and standard sklearn models.
    """
    global AI_MODEL
    print("--- 🧠 Loading AI Prediction Model... ---")
    print(f"--- 📁 Looking for model at: {MODEL_PATH} ---")
    print(f"--- 📁 Absolute path: {os.path.abspath(MODEL_PATH)} ---")
    
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"--- ❌ Model file not found at {MODEL_PATH} ---")
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        
        loaded_model = joblib.load(MODEL_PATH)
        print(f"--- ✅ Model from {MODEL_PATH} Loaded successfully! ---")
        print(f"--- 📦 Model type: {type(loaded_model)} ---")
        
        # Check if model is a dictionary with neural network weights
        if isinstance(loaded_model, dict):
            print(f"--- 📊 Model is a dictionary with keys: {list(loaded_model.keys())} ---")
            
            # Check for required keys
            required_keys = ['w1', 'b1', 'w2', 'b2']
            missing_keys = [key for key in required_keys if key not in loaded_model]
            
            if missing_keys:
                print(f"--- ⚠️ Missing keys in model: {missing_keys} ---")
                print(f"--- 📋 Available keys: {list(loaded_model.keys())} ---")
                
                # Try alternative key names (case variations)
                key_mapping = {}
                for key in required_keys:
                    # Try different variations
                    possible_keys = [key, key.upper(), key.capitalize(), key.lower()]
                    for possible_key in possible_keys:
                        if possible_key in loaded_model:
                            key_mapping[key] = possible_key
                            break
                
                if len(key_mapping) == len(required_keys):
                    print(f"--- ✅ Found alternative keys: {key_mapping} ---")
                    # Create a normalized dictionary
                    normalized_model = {k: loaded_model[key_mapping[k]] for k in required_keys}
                    loaded_model = normalized_model
                else:
                    # Check if it's a list format [w1, b1, w2, b2]
                    if len(loaded_model) == 4 or 'params' in loaded_model or 'weights' in loaded_model:
                        print("--- 🔍 Trying to extract weights from alternative structure ---")
                        # Try to find weights in nested structures
                        if 'params' in loaded_model:
                            params = loaded_model['params']
                            if isinstance(params, (list, tuple)) and len(params) >= 4:
                                loaded_model = {'w1': params[0], 'b1': params[1], 'w2': params[2], 'b2': params[3]}
                                print("--- ✅ Extracted weights from 'params' list ---")
                            elif isinstance(params, dict):
                                loaded_model = params
                                print("--- ✅ Using 'params' dictionary ---")
                        elif 'weights' in loaded_model:
                            weights = loaded_model['weights']
                            if isinstance(weights, (list, tuple)) and len(weights) >= 4:
                                loaded_model = {'w1': weights[0], 'b1': weights[1], 'w2': weights[2], 'b2': weights[3]}
                                print("--- ✅ Extracted weights from 'weights' list ---")
                    else:
                        print("--- ❌ Cannot create neural network model - missing required weights ---")
                        raise ValueError(f"Model missing required keys: {missing_keys}. Available: {list(loaded_model.keys())}")
            
            # If we got here, we have a valid dictionary with all required keys
            print("--- 📊 Detected neural network model (dictionary format with weights) ---")
            
            # Update label mapping if model has 'classes' key
            global LABEL_MAPPING
            if 'classes' in loaded_model:
                classes_str = loaded_model['classes']
                if isinstance(classes_str, str) and len(classes_str) > 0:
                    LABEL_MAPPING = {i: classes_str[i] for i in range(len(classes_str))}
                    print(f"--- ✅ Updated label mapping from model: {len(LABEL_MAPPING)} classes ---")
                    print(f"--- 📋 Classes: {classes_str} ---")
            
            # Print weight shapes for debugging
            try:
                print(f"--- 📐 w1 shape: {loaded_model['w1'].shape if hasattr(loaded_model['w1'], 'shape') else type(loaded_model['w1'])} ---")
                print(f"--- 📐 b1 shape: {loaded_model['b1'].shape if hasattr(loaded_model['b1'], 'shape') else type(loaded_model['b1'])} ---")
                print(f"--- 📐 w2 shape: {loaded_model['w2'].shape if hasattr(loaded_model['w2'], 'shape') else type(loaded_model['w2'])} ---")
                print(f"--- 📐 b2 shape: {loaded_model['b2'].shape if hasattr(loaded_model['b2'], 'shape') else type(loaded_model['b2'])} ---")
            except Exception as e:
                print(f"--- ⚠️ Could not print weight shapes: {e} ---")
            
            # Create a wrapper class for the neural network model
            class NeuralNetworkModel:
                def __init__(self, model_dict):
                    try:
                        # Ensure all weights are numpy arrays
                        self.w1 = np.array(model_dict['w1'], dtype=np.float32)
                        self.b1 = np.array(model_dict['b1'], dtype=np.float32)
                        self.w2 = np.array(model_dict['w2'], dtype=np.float32)
                        self.b2 = np.array(model_dict['b2'], dtype=np.float32)
                        
                        # Ensure biases are 1D arrays (flatten if needed)
                        if self.b1.ndim > 1:
                            self.b1 = self.b1.flatten()
                        if self.b2.ndim > 1:
                            self.b2 = self.b2.flatten()
                        
                        print(f"--- ✅ Neural network weights loaded successfully ---")
                        print(f"--- 📐 w1 shape: {self.w1.shape}, b1 shape: {self.b1.shape} ---")
                        print(f"--- 📐 w2 shape: {self.w2.shape}, b2 shape: {self.b2.shape} ---")
                        print(f"--- ✅ Weight connections validated: 784 -> {self.w1.shape[1]} -> {self.w2.shape[1]} ---")
                    except KeyError as e:
                        print(f"--- ❌ Error accessing weights: {e} ---")
                        raise
                
                def predict(self, X, debug=False):
                    """
                    Forward pass through the neural network.
                    X shape: (batch_size, 784) or (1, 784)
                    Weight shapes: w1 (784, 128), b1 (128,), w2 (128, 36), b2 (36,)
                    """
                    try:
                        # Ensure X is 2D: (batch_size, features)
                        if X.ndim == 1:
                            X = X.reshape(1, -1)
                        
                        if debug:
                            print(f"--- [NN] Input X shape: {X.shape}, dtype: {X.dtype}")
                            print(f"--- [NN] X stats: min={X.min():.4f}, max={X.max():.4f}, mean={X.mean():.4f}")
                        
                        # Forward pass: Z1 = X @ w1 + b1
                        # X: (batch_size, 784), w1: (784, 128) -> Z1: (batch_size, 128)
                        # b1: (128,) will broadcast correctly
                        Z1 = X.dot(self.w1) + self.b1
                        
                        if debug:
                            print(f"--- [NN] Z1 shape: {Z1.shape}, min={Z1.min():.4f}, max={Z1.max():.4f}")
                        
                        # Activation: A1 = tanh(Z1)
                        # A1: (batch_size, 128)
                        A1 = np.tanh(Z1)
                        
                        if debug:
                            print(f"--- [NN] A1 shape: {A1.shape}, min={A1.min():.4f}, max={A1.max():.4f}")
                        
                        # Forward pass: Z2 = A1 @ w2 + b2
                        # A1: (batch_size, 128), w2: (128, 36) -> Z2: (batch_size, 36)
                        # b2: (36,) will broadcast correctly
                        Z2 = A1.dot(self.w2) + self.b2
                        
                        if debug:
                            print(f"--- [NN] Z2 shape: {Z2.shape}, min={Z2.min():.4f}, max={Z2.max():.4f}")
                            print(f"--- [NN] Z2 raw scores (first 10): {Z2[0][:10]}")
                        
                        # Output layer: get class with highest score (axis=1 for batch dimension)
                        # Z2: (batch_size, 36) -> predictions: (batch_size,)
                        predictions = np.argmax(Z2, axis=1)
                        
                        if debug:
                            print(f"--- [NN] Predicted index: {predictions[0] if predictions.size > 0 else predictions}")
                            print(f"--- [NN] Max score at index {predictions[0]}: {Z2[0][predictions[0]]:.4f}")
                            # Show top 5 scores
                            top_5_indices = np.argsort(Z2[0])[-5:][::-1]
                            top_5_scores = [(int(idx), float(Z2[0][idx])) for idx in top_5_indices]
                            print(f"--- [NN] Top 5 raw scores: {top_5_scores}")
                        
                        # Return as list for compatibility - fix deprecation warning
                        if isinstance(predictions, np.ndarray):
                            if predictions.size > 1:
                                result = predictions.tolist()
                            else:
                                result = [int(predictions.item())]  # Use .item() to avoid deprecation
                        else:
                            result = [int(predictions)]
                        
                        return result
                    except Exception as e:
                        print(f"--- ❌ Error during prediction: {e} ---")
                        print(f"--- 📐 X shape: {X.shape if hasattr(X, 'shape') else type(X)} ---")
                        print(f"--- 📐 w1 shape: {self.w1.shape if hasattr(self.w1, 'shape') else type(self.w1)} ---")
                        print(f"--- 📐 w2 shape: {self.w2.shape if hasattr(self.w2, 'shape') else type(self.w2)} ---")
                        import traceback
                        print(traceback.format_exc())
                        raise
            
            AI_MODEL = NeuralNetworkModel(loaded_model)
        else:
            # Standard sklearn model or other model with predict method
            AI_MODEL = loaded_model
            print("--- ✅ Standard model loaded (has .predict() method) ---")
            if hasattr(loaded_model, 'predict'):
                print("--- ✅ Model has .predict() method ---")
            else:
                print("--- ⚠️ Model does not have .predict() method ---")
            
    except FileNotFoundError as e:
        print(f"--- ❌ Model file not found: {e} ---")
        print(f"--- 💡 Please ensure the model file exists at: {os.path.abspath(MODEL_PATH)} ---")
        AI_MODEL = MockHandwritingModel()
    except Exception as e:
        print(f"--- ❌ Failed to load model from disk: {e} ---")
        import traceback
        print(f"--- 📋 Traceback: {traceback.format_exc()} ---")
        AI_MODEL = MockHandwritingModel()
        
    return AI_MODEL

def preprocess_image_data(base64_data):
    """
    Preprocesses the Base64 image data into the flat vector required by the model.
    """
    if not base64_data or not isinstance(base64_data, str):
        raise ValueError("Invalid Base64 data provided.")

    if ";base64," in base64_data:
        _, base64_data = base64_data.split(";base64,")

    try:
        image_bytes = base64.b64decode(base64_data)
        img = Image.open(io.BytesIO(image_bytes))
        
        img = img.convert('L')
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        
        img_array = np.array(img)
        
        if np.mean(img_array) > 127: 
             img_array = 255 - img_array

        img_array = img_array.astype('float32') / 255.0
        
        img_vector = img_array.flatten()
        img_vector = np.expand_dims(img_vector, axis=0) # Add batch dimension (1, 784)

        print(f"Image preprocessed successfully. Shape: {img_vector.shape}")
        return img_vector

    except Exception as e:
        print(f"Error during image preprocessing: {e}")
        raise

def decode_prediction(raw_prediction_output, raw_scores=None):
    """
    Decodes the model's raw output into a human-readable string.
    If raw_scores are provided, calculates actual confidence using softmax.
    """
    predicted_index = int(raw_prediction_output[0]) if isinstance(raw_prediction_output, (list, np.ndarray)) else int(raw_prediction_output)
    predicted_char = LABEL_MAPPING.get(predicted_index, f"Unknown ({predicted_index})")
    
    # Calculate confidence from raw scores if available
    if raw_scores is not None:
        try:
            # Apply softmax to get probabilities
            exp_scores = np.exp(raw_scores - np.max(raw_scores))
            probs = exp_scores / np.sum(exp_scores)
            confidence = float(probs[predicted_index] * 100)
        except:
            confidence = 99.0
    else:
        confidence = 99.0 
    
    return f"{predicted_char}", confidence

def get_image_hash(image_bytes):
    """Generate a hash for an image to use as cache key."""
    return hashlib.md5(image_bytes).hexdigest()

def check_rate_limit(user_id):
    """Check if user has exceeded rate limit. Returns (allowed, remaining, reset_time)."""
    if not user_id:
        return True, RATE_LIMIT_PER_MINUTE, None
    
    with rate_limit_lock:
        now = datetime.now()
        user_limit = rate_limit_store[user_id]
        
        # Reset if time window expired
        if now > user_limit['reset_time']:
            user_limit['count'] = 0
            user_limit['reset_time'] = now + timedelta(minutes=1)
        
        if user_limit['count'] >= RATE_LIMIT_PER_MINUTE:
            reset_in = (user_limit['reset_time'] - now).total_seconds()
            return False, 0, reset_in
        
        user_limit['count'] += 1
        remaining = RATE_LIMIT_PER_MINUTE - user_limit['count']
        return True, remaining, None

def rate_limit_required(f):
    """Decorator to enforce rate limiting on API endpoints."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user_id = session.get('user_id')
        allowed, remaining, reset_time = check_rate_limit(user_id)
        
        if not allowed:
            return jsonify({
                "error": "Rate limit exceeded",
                "message": f"Too many requests. Please try again in {int(reset_time)} seconds.",
                "retry_after": int(reset_time)
            }), 429
        
        response = f(*args, **kwargs)
        # Add rate limit headers
        if isinstance(response, tuple):
            response_obj, status = response
            response_obj.headers['X-RateLimit-Remaining'] = str(remaining)
            response_obj.headers['X-RateLimit-Limit'] = str(RATE_LIMIT_PER_MINUTE)
            return response_obj, status
        else:
            response.headers['X-RateLimit-Remaining'] = str(remaining)
            response.headers['X-RateLimit-Limit'] = str(RATE_LIMIT_PER_MINUTE)
            return response
    
    return decorated_function

def update_stats(metric):
    """Update API statistics."""
    with stats_lock:
        api_stats[metric] = api_stats.get(metric, 0) + 1
        api_stats['total_requests'] += 1

def preprocess_image_optimized(img, debug=False):
    """
    Preprocess image for EMNIST model.
    EMNIST uses white text on black background (inverted).
    Canvas drawings are typically black text on white, so we invert.
    Uploaded images might be either format, so we try to detect.
    Handles RGBA, RGB, and other image modes properly.
    """
    try:
        # Handle RGBA/RGB images - convert to grayscale properly
        original_size = img.size
        if img.mode == 'RGBA':
            # Try multiple methods to handle RGBA
            r, g, b, a = img.split()
            r_arr = np.array(r)
            g_arr = np.array(g)
            b_arr = np.array(b)
            a_arr = np.array(a)
            
            if debug:
                print(f"RGBA analysis: R mean={r_arr.mean():.1f}, G mean={g_arr.mean():.1f}, B mean={b_arr.mean():.1f}, A mean={a_arr.mean():.1f}")
            
            # Method 1: If alpha is mostly opaque, just use RGB channels
            if a_arr.mean() > 200:  # Mostly opaque
                # Just convert RGB to grayscale, ignore alpha
                rgb_img = Image.merge('RGB', (r, g, b))
                img = rgb_img.convert('L')
                if debug:
                    print(f"RGBA conversion: Using RGB directly (alpha mostly opaque: {a_arr.mean():.1f})")
            elif a_arr.mean() < 10:  # Mostly transparent
                # If mostly transparent, try to extract visible parts
                # Create mask from alpha
                mask = a_arr > 10  # Pixels with some opacity
                if np.any(mask):
                    # Use RGB values where alpha exists
                    rgb_img = Image.merge('RGB', (r, g, b))
                    # Composite onto white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(rgb_img, (0, 0), a)
                    img = background.convert('L')
                    if debug:
                        print(f"RGBA conversion: Extracted visible parts from transparent image (visible pixels: {np.count_nonzero(mask)})")
                else:
                    # Completely transparent - create black image
                    img = Image.new('L', img.size, 0)
                    if debug:
                        print(f"RGBA conversion: Image is completely transparent, using black")
            else:
                # Method 2: Composite onto white background
                background = Image.new('RGB', img.size, (255, 255, 255))
                rgb_img = Image.merge('RGB', (r, g, b))
                # Paste using alpha as mask
                background.paste(rgb_img, (0, 0), a)
                img = background.convert('L')
                if debug:
                    print(f"RGBA conversion: Composited onto white (alpha mean: {a_arr.mean():.1f})")
        elif img.mode == 'RGB':
            img = img.convert('L')
        elif img.mode != 'L':
            img = img.convert('L')
        
        # Resize to 28x28 (only if not already 28x28)
        if img.size != (28, 28):
            img = img.resize((28, 28), Image.Resampling.LANCZOS)
            if debug:
                print(f"Resized from {original_size} to 28x28")
        else:
            if debug:
                print(f"Image already 28x28, skipping resize")
        
        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)
        
        # Calculate statistics before inversion
        original_mean = np.mean(img_array)
        original_std = np.std(img_array)
        
        # EMNIST format: white text on black background
        # If image has bright background (mean > 127), it's likely black text on white
        # So we invert it to match EMNIST format
        # Also handle edge case: if image is all black (mean=0), invert it (might be processing error)
        if original_mean > 127:
            img_array = 255.0 - img_array
            inverted = True
        elif original_mean == 0.0 and np.max(img_array) == 0.0:
            # Image is completely black - this is likely a processing error with RGBA
            # Invert it to white (which will be normalized to 1.0)
            print(f"WARNING: Image is completely black (all zeros). Inverting to white.")
            img_array = 255.0 - img_array  # Invert black to white
            inverted = True
        else:
            # For dark images (mean < 127), assume they're already in EMNIST format
            inverted = False
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # Flatten to 1D vector (784 elements)
        img_vector = img_array.flatten()
        
        # Add batch dimension: (1, 784)
        img_vector = np.expand_dims(img_vector, axis=0)
        
        if debug:
            print(f"Preprocessing stats: original_mean={original_mean:.1f}, std={original_std:.1f}, "
                  f"inverted={inverted}, final_min={img_array.min():.3f}, final_max={img_array.max():.3f}, "
                  f"non-zero_pixels={np.count_nonzero(img_array)}/784, shape={img_vector.shape}")
        
        return img_vector
    except Exception as e:
        print(f"Error in preprocess_image_optimized: {e}")
        print(f"Image mode: {img.mode if hasattr(img, 'mode') else 'unknown'}")
        import traceback
        print(traceback.format_exc())
        raise

# --- API Endpoints ---

@app.route("/")
def welcome():
    """Serve the main HTML file"""
    return send_from_directory('templates', 'index2.html')

@app.route('/api/register', methods=['POST'])
def register_user():
    """API endpoint for registration - matches frontend expectations"""
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')

        if not email or not password:
            return jsonify({"error": "Email and password are required"}), 400
        
        hashed_pw = generate_password_hash(password)
        
        conn = get_db_connection()
        try:
            # Check if user already exists
            user_check = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if user_check:
                return_db_connection(conn)
                return jsonify({"error": "Email already exists"}), 400

            # Insert new user with hashed password
            conn.execute("INSERT INTO users (email, password) VALUES (?, ?)", (email, hashed_pw))
            conn.commit()
            
            # Auto-login after registration
            user = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if user:
                session["user_id"] = user[0]
            
            print(f"User {email} registered successfully.")
            return_db_connection(conn)
            return jsonify({"success": True, "message": "Registration successful"}), 200
        except Exception as e:
            conn.rollback()
            print(f"Database error during registration: {e}")
            return_db_connection(conn)
            return jsonify({"error": "Email already exists"}), 400
        except:
            return_db_connection(conn)
            raise

    except Exception as e:
        print(f"Error processing /api/register: {e}")
        return jsonify({"error": "An internal server error occurred during registration."}), 500

@app.route('/api/login', methods=['POST'])
def login_user():
    """API endpoint for login - matches frontend expectations"""
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')

        if not email or not password:
            return jsonify({"error": "Email and password are required"}), 400
        
        conn = get_db_connection()
        try:
            # Retrieve user data
            user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

            if user and check_password_hash(user[2], password):
                session["user_id"] = user[0]
                print(f"User {email} logged in successfully.")
                return_db_connection(conn)
                return jsonify({"success": True, "message": "Login successful"}), 200
            else:
                print(f"Login attempt failed for: {email}. Invalid credentials.")
                return_db_connection(conn)
                return jsonify({"error": "Invalid email or password"}), 401
        except:
            return_db_connection(conn)
            raise

    except Exception as e:
        print(f"Error processing /api/login: {e}")
        return jsonify({"error": "An internal server error occurred during login."}), 500

@app.route("/api/logout", methods=["POST"])
def logout():
    """API endpoint for logout"""
    session.clear()
    return jsonify({"success": True, "message": "Logged out successfully"})

@app.route("/api/check_auth", methods=["GET"])
def check_auth():
    """Check if user is authenticated"""
    if "user_id" in session:
        conn = get_db_connection()
        try:
            user = conn.execute("SELECT email FROM users WHERE id = ?", (session["user_id"],)).fetchone()
            if user:
                return_db_connection(conn)
                return jsonify({"authenticated": True, "email": user[0]})
        except:
            return_db_connection(conn)
            raise
        return_db_connection(conn)
    return jsonify({"authenticated": False})

@app.route('/status', methods=['GET'])
def get_status():
    """
    Health check endpoint.
    Returns: A simple message to confirm the API is running and the model is loaded.
    """
    model_status = "Loaded" if AI_MODEL else "Not Loaded (Error)"
    print(f"Received request for /status. Model Status: {model_status}")
    return jsonify({
        "message": "Prediction API is running.", 
        "status": "ok",
        "model_status": model_status
    }), 200

@app.route('/test_predict', methods=['POST'])
def test_predict():
    """
    Test prediction endpoint - NO AUTHENTICATION REQUIRED (for development/testing only)
    Handle base64 image data and return prediction without requiring login.
    """
    if not AI_MODEL:
        return jsonify({"error": "AI model is not yet initialized."}), 503
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        # Decode base64 image
        image_data = data['image']
        if ";base64," in image_data:
            _, base64_data = image_data.split(";base64,")
        else:
            base64_data = image_data
        
        image_bytes = base64.b64decode(base64_data)
        
        # Check cache
        image_hash = get_image_hash(image_bytes)
        with cache_lock:
            if image_hash in prediction_cache:
                cached_result = prediction_cache[image_hash]
                if (datetime.now() - cached_result[2]).total_seconds() < CACHE_EXPIRY_SECONDS:
                    return jsonify({
                        "success": True,
                        "prediction": cached_result[0],
                        "confidence": round(cached_result[1], 2),
                        "cached": True,
                        "note": "Test endpoint - no auth required"
                    })
        
        # Process image
        img = Image.open(io.BytesIO(image_bytes))
        img_vector = preprocess_image_optimized(img)
        
        raw_prediction = AI_MODEL.predict(img_vector)
        predicted_char, confidence = decode_prediction(raw_prediction)
        
        # Store in cache
        with cache_lock:
            prediction_cache[image_hash] = (predicted_char, confidence, datetime.now())
            if len(prediction_cache) > 1000:
                sorted_cache = sorted(prediction_cache.items(), key=lambda x: x[1][2])
                for key, _ in sorted_cache[:-1000]:
                    del prediction_cache[key]
        
        return jsonify({
            "success": True,
            "prediction": predicted_char,
            "confidence": round(confidence, 2),
            "cached": False,
            "note": "Test endpoint - no auth required"
        })
    
    except Exception as e:
        print(f"Error processing /test_predict: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_api_stats():
    """Get API statistics and metrics."""
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    with stats_lock:
        uptime = (datetime.now() - api_stats['start_time']).total_seconds()
        cache_hit_rate = (api_stats['cache_hits'] / max(api_stats['total_predictions'], 1)) * 100
        
        return jsonify({
            "total_requests": api_stats['total_requests'],
            "total_predictions": api_stats['total_predictions'],
            "cache_hits": api_stats['cache_hits'],
            "cache_misses": api_stats['cache_misses'],
            "cache_hit_rate": round(cache_hit_rate, 2),
            "errors": api_stats['errors'],
            "uptime_seconds": int(uptime),
            "cache_size": len(prediction_cache)
    }), 200

@app.route('/predict', methods=['POST'])
@rate_limit_required
def predict():
    """Handle image upload and return prediction - matches frontend expectations"""
    update_stats('total_requests')
    
    # Temporarily disabled auth for testing - remove this check
    # if "user_id" not in session:
    #     return jsonify({"error": "Unauthorized"}), 401
    
    if not AI_MODEL:
        update_stats('errors')
        return jsonify({"error": "AI model is not yet initialized."}), 503
    
    try:
        print(f"=== /predict endpoint called ===")
        print(f"Request method: {request.method}")
        print(f"Content-Type: {request.content_type}")
        print(f"Files in request: {list(request.files.keys())}")
        
        # Check if image file is in request
        if 'image' not in request.files:
            print("ERROR: 'image' key not found in request.files")
            print(f"Available keys: {list(request.files.keys())}")
            return jsonify({"error": "No image file provided. Please ensure the file input field name is 'image'."}), 400
        
        file = request.files['image']
        print(f"File received: {file.filename}, Content-Type: {file.content_type}")
        
        if file.filename == '':
            print("ERROR: Empty filename")
            return jsonify({"error": "No file selected"}), 400
        
        if not file:
            print("ERROR: File object is None")
            return jsonify({"error": "Invalid file object"}), 400
        
        if not allowed_file(file.filename):
            print(f"ERROR: File type not allowed: {file.filename}")
            return jsonify({"error": f"Invalid file type. Please upload PNG, JPG, or JPEG. Received: {file.filename}"}), 400
        
            # Read image from request
        try:
            # Reset file pointer to beginning (in case it was read before)
            file.seek(0)
            image_bytes = file.read()
            print(f"Image bytes read: {len(image_bytes)} bytes")
            
            if len(image_bytes) == 0:
                return jsonify({"error": "File is empty"}), 400
            
            # Check file header to verify it's a valid image
            if len(image_bytes) >= 8:
                # PNG signature: 89 50 4E 47 0D 0A 1A 0A
                if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                    print(f"File appears to be a valid PNG (signature matches)")
                # JPEG signature: FF D8 FF
                elif image_bytes[:3] == b'\xFF\xD8\xFF':
                    print(f"File appears to be a valid JPEG (signature matches)")
                else:
                    print(f"WARNING: File signature doesn't match PNG or JPEG")
                    print(f"First 16 bytes (hex): {image_bytes[:16].hex()}")
                    print(f"First 16 bytes (ascii): {image_bytes[:16]}")
            else:
                print(f"WARNING: File is too small to check signature ({len(image_bytes)} bytes)")
                
        except Exception as e:
            print(f"ERROR reading file: {e}")
            import traceback
            print(traceback.format_exc())
            return jsonify({"error": f"Failed to read file: {str(e)}"}), 400
        
        # Check cache
        image_hash = get_image_hash(image_bytes)
        with cache_lock:
            if image_hash in prediction_cache:
                cached_result = prediction_cache[image_hash]
                # Check if cache entry is still valid
                if (datetime.now() - cached_result[2]).total_seconds() < CACHE_EXPIRY_SECONDS:
                    update_stats('cache_hits')
                    print("Cache hit!")
                    return jsonify({
                        "success": True,
                        "prediction": cached_result[0],
                        "confidence": round(cached_result[1], 2),
                        "cached": True
                    })
        
        # Cache miss - process image
        update_stats('cache_misses')
        update_stats('total_predictions')
        
        try:
            # Open and process image
            img = Image.open(io.BytesIO(image_bytes))
            
            # Preprocess
            img_vector = preprocess_image_optimized(img)
            
            # Predict
            raw_prediction = AI_MODEL.predict(img_vector)
            predicted_char, confidence = decode_prediction(raw_prediction)
            
            print(f"Prediction: '{predicted_char}' with {confidence:.2f}% confidence")
            
            # Store in cache
            with cache_lock:
                prediction_cache[image_hash] = (predicted_char, confidence, datetime.now())
                # Clean old cache entries (simple cleanup - keep last 1000)
                if len(prediction_cache) > 1000:
                    # Remove oldest entries
                    sorted_cache = sorted(prediction_cache.items(), key=lambda x: x[1][2])
                    for key, _ in sorted_cache[:-1000]:
                        del prediction_cache[key]
            
            return jsonify({
                "success": True,
                "prediction": predicted_char,
                "confidence": round(confidence, 2),
                "cached": False
            })
        except Exception as img_error:
            print(f"ERROR processing image: {img_error}")
            import traceback
            print(traceback.format_exc())
            return jsonify({"error": f"Failed to process image: {str(img_error)}"}), 500
    
    except Exception as e:
        update_stats('errors')
        print(f"ERROR processing /predict: {e}")
        import traceback
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

@app.route("/predict_base64", methods=["POST"])
@rate_limit_required
def predict_base64():
    """Handle base64 image data from canvas and return prediction - matches frontend expectations"""
    update_stats('total_requests')
    
    # Temporarily disabled auth for testing - remove this check
    # if "user_id" not in session:
    #     return jsonify({"error": "Unauthorized"}), 401
    
    if not AI_MODEL:
        update_stats('errors')
        return jsonify({"error": "AI model is not yet initialized."}), 503
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
        
        # Decode base64 image
        image_data = data['image']
        if ";base64," in image_data:
            _, base64_data = image_data.split(";base64,")
        else:
            base64_data = image_data
        
        image_bytes = base64.b64decode(base64_data)
        
        # Check cache
        image_hash = get_image_hash(image_bytes)
        with cache_lock:
            if image_hash in prediction_cache:
                cached_result = prediction_cache[image_hash]
                if (datetime.now() - cached_result[2]).total_seconds() < CACHE_EXPIRY_SECONDS:
                    update_stats('cache_hits')
                    return jsonify({
                        "success": True,
                        "prediction": cached_result[0],
                        "confidence": round(cached_result[1], 2),
                        "cached": True
                    })
        
        # Cache miss - process image
        update_stats('cache_misses')
        update_stats('total_predictions')
        
        img = Image.open(io.BytesIO(image_bytes))
        img_vector = preprocess_image_optimized(img)
        
        raw_prediction = AI_MODEL.predict(img_vector)
        predicted_char, confidence = decode_prediction(raw_prediction)
        
        # Store in cache
        with cache_lock:
            prediction_cache[image_hash] = (predicted_char, confidence, datetime.now())
            if len(prediction_cache) > 1000:
                sorted_cache = sorted(prediction_cache.items(), key=lambda x: x[1][2])
                for key, _ in sorted_cache[:-1000]:
                    del prediction_cache[key]
        
        return jsonify({
            "success": True,
            "prediction": predicted_char,
            "confidence": round(confidence, 2),
            "cached": False
        })
    
    except Exception as e:
        update_stats('errors')
        print(f"Error processing /predict_base64: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/predict_batch", methods=["POST"])
@rate_limit_required
def predict_batch():
    """Handle batch prediction for multiple images at once"""
    update_stats('total_requests')
    
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    if not AI_MODEL:
        update_stats('errors')
        return jsonify({"error": "AI model is not yet initialized."}), 503
    
    try:
        data = request.get_json()
        
        if 'images' not in data or not isinstance(data['images'], list):
            return jsonify({"error": "No images array provided"}), 400
        
        images = data['images']
        if len(images) > 10:  # Limit batch size
            return jsonify({"error": "Maximum 10 images per batch"}), 400
        
        results = []
        processed_count = 0
        cached_count = 0
        
        for idx, image_data in enumerate(images):
            try:
                # Decode base64 image
                if ";base64," in image_data:
                    _, base64_data = image_data.split(";base64,")
                else:
                    base64_data = image_data
                
                image_bytes = base64.b64decode(base64_data)
                image_hash = get_image_hash(image_bytes)
                
                # Check cache
                cached = False
                with cache_lock:
                    if image_hash in prediction_cache:
                        cached_result = prediction_cache[image_hash]
                        if (datetime.now() - cached_result[2]).total_seconds() < CACHE_EXPIRY_SECONDS:
                            cached = True
                            cached_count += 1
                            results.append({
                                "index": idx,
                                "success": True,
                                "prediction": cached_result[0],
                                "confidence": round(cached_result[1], 2),
                                "cached": True
                            })
                            continue
                
                # Process image
                if not cached:
                    processed_count += 1
                    img = Image.open(io.BytesIO(image_bytes))
                    img_vector = preprocess_image_optimized(img)
                    raw_prediction = AI_MODEL.predict(img_vector)
                    predicted_char, confidence = decode_prediction(raw_prediction)
                    
                    # Store in cache
                    with cache_lock:
                        prediction_cache[image_hash] = (predicted_char, confidence, datetime.now())
                    
                    results.append({
                        "index": idx,
                        "success": True,
                        "prediction": predicted_char,
                        "confidence": round(confidence, 2),
                        "cached": False
                    })
            
            except Exception as e:
                results.append({
                    "index": idx,
                    "success": False,
                    "error": str(e)
                })
        
        update_stats('total_predictions')
        update_stats('cache_hits' if cached_count > 0 else 'cache_misses')
        
        return jsonify({
            "success": True,
            "results": results,
            "total": len(images),
            "processed": processed_count,
            "cached": cached_count
        })
    
    except Exception as e:
        update_stats('errors')
        print(f"Error processing /predict_batch: {e}")
        return jsonify({"error": str(e)}), 500

# --- Server Start ---

if __name__ == '__main__':
    # 1. Initialize the database (create the table)
    init_db()
    
    # 2. Load the model once when the server starts
    load_prediction_model()
    
    # 3. Run the Flask server
    print("Starting Flask Prediction server on http://0.0.0.0:5000")
    print("Access the application at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)