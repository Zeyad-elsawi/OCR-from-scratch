"""
Arabic OCR Web App with Streamlit
==================================
A beautiful web interface for Arabic text recognition!

Run: streamlit run app_arabic_streamlit.py
"""

import streamlit as st
import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Arabic OCR Recognition",
    page_icon="🕌",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .big-font {
        font-size:50px !important;
        font-weight: bold;
        color: #1f77b4;
        direction: rtl;
        text-align: right;
    }
    .arabic-text {
        font-size:24px !important;
        direction: rtl;
        text-align: right;
        font-family: 'Arial', 'Tahoma', sans-serif;
    }
    .confidence-high {
        color: #2ecc71;
        font-weight: bold;
    }
    .confidence-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .confidence-low {
        color: #e74c3c;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_arabic_model():
    """Load Arabic OCR model - tries multiple model files"""
    # Try different model file names
    possible_models = [
        'arabic_ocr_model.h5',
        'arabic_crnn_ctc.h5',
        'arabic_ocr_model_best.h5',
        'arabic_crnn_ctc_best.h5'
    ]
    
    model_path = None
    for path in possible_models:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        return None, None, "Arabic model not found. Tried: " + ", ".join(possible_models)
    
    # Define Arabic character set (same as app_arabic.py)
    # IMPORTANT: Order must match exactly how the model was trained!
    ARABIC_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي" + "ةأإآؤئى"
    ARABIC_NUMBERS = "٠١٢٣٤٥٦٧٨٩"
    ENGLISH_NUMBERS = "0123456789"
    PUNCT = "،؛؟.:-_()[]{}\"'/ "
    CHARS = ARABIC_LETTERS + ARABIC_NUMBERS + ENGLISH_NUMBERS + PUNCT
    
    # Create character mappings
    # Model uses 1-indexed: 0=blank, 1=first char, 2=second char, etc.
    char_to_idx = {c: i + 1 for i, c in enumerate(CHARS)}
    idx_to_char = {i + 1: c for i, c in enumerate(CHARS)}
    idx_to_char[0] = ""  # CTC blank token
    
    # Debug: Print first few mappings to verify
    print(f"   Character set length: {len(CHARS)}")
    print(f"   First 5 chars: {CHARS[:5]}")
    print(f"   First 5 mappings: {[(i, idx_to_char[i]) for i in range(1, min(6, len(CHARS)+1))]}")
    
    # Try to load mappings from file, otherwise use hardcoded
    mappings_path = 'arabic_char_mappings.pkl'
    if os.path.exists(mappings_path):
        try:
            with open(mappings_path, 'rb') as f:
                loaded_mappings = pickle.load(f)
                # Use loaded mappings if they have the right structure
                if 'idx_to_char' in loaded_mappings:
                    idx_to_char = loaded_mappings['idx_to_char']
                elif 'num_to_char' in loaded_mappings:
                    idx_to_char = loaded_mappings['num_to_char']
        except:
            pass  # Use hardcoded mappings if file load fails
    
    mappings = {
        'char_to_idx': char_to_idx,
        'idx_to_char': idx_to_char,
        'num_to_char': idx_to_char,  # Alias for compatibility
        'num_classes': len(CHARS) + 1,
        'chars': CHARS
    }
    
    try:
        model = load_model(model_path)
        return model, mappings, None
    except Exception as e:
        return None, None, f"Error loading model {model_path}: {str(e)}"

def preprocess_arabic_image(image, target_width=200, target_height=32):
    """Preprocess uploaded image for Arabic OCR model"""
    # Convert PIL Image to numpy array
    img_array = np.array(image)
    
    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Resize to model input size
    img_resized = cv2.resize(img_array, (target_width, target_height))
    
    # Normalize
    img_normalized = img_resized / 255.0
    
    # Reshape for model input
    img_final = img_normalized.reshape(1, target_height, target_width, 1)
    
    return img_final, img_resized

def extract_arabic_text_lines(image, min_height=10, min_width=50):
    """Extract individual text lines from Arabic document"""
    # Convert PIL to numpy
    img_array = np.array(image)
    
    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Apply binary threshold
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morphological operations to connect text horizontally
    # Note: Arabic text is RTL, but we process left-to-right for line detection
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    
    # Find contours (text line regions)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours top to bottom (for Arabic, we might want bottom to top, but LTR processing is fine)
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[1])
    
    # Extract text line images
    line_images = []
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter out noise
        if h < min_height or w < min_width:
            continue
        
        # Add padding
        padding = 5
        y1 = max(0, y - padding)
        y2 = min(gray.shape[0], y + h + padding)
        x1 = max(0, x - padding)
        x2 = min(gray.shape[1], x + w + padding)
        
        # Extract line
        line_img = gray[y1:y2, x1:x2]
        line_images.append(line_img)
    
    return line_images

def normalize_arabic_line_image(line_img):
    """Normalize extracted line to match training data appearance"""
    if len(line_img.shape) == 3:
        line_img = cv2.cvtColor(line_img, cv2.COLOR_RGB2GRAY)
    
    # Keep it simple - just ensure it's grayscale and in 0-255 range
    # Don't over-process - training data was just resized and normalized
    if line_img.max() > 1.0:
        # Already in 0-255 range
        pass
    else:
        # Convert from 0-1 to 0-255
        line_img = (line_img * 255).astype(np.uint8)
    
    return line_img

def decode_arabic_predictions(predictions, num_to_char):
    """Decode CTC predictions to Arabic text (proper CTC decoding)"""
    # CTC decoding: greedy approach
    # predictions shape: (batch, time_steps, num_classes)
    pred = predictions[0]  # Get first (and only) prediction
    pred_indices = np.argmax(pred, axis=-1)  # Get most likely class at each time step
    
    # CTC decoding: remove blanks (0) and consecutive duplicates
    decoded_chars = []
    prev_idx = -1
    
    for idx in pred_indices:
        # Skip blank tokens (0) and consecutive duplicates
        if idx != 0 and idx != prev_idx:
            if idx in num_to_char:
                char = num_to_char[idx]
                if char:
                    decoded_chars.append(char)
        prev_idx = idx
    
    text = ''.join(decoded_chars)
    return text

def decode_arabic_predictions_flexible(predictions, mappings, num_classes):
    """Flexible decoding - uses exact same logic as app_arabic.py decode_ctc()"""
    # Use the exact same decoding logic as the training script
    pred = predictions[0]  # Get first prediction: (time_steps, num_classes)
    pred_indices = np.argmax(pred, axis=-1)  # Shape: (time_steps,)
    
    # Get idx_to_char mapping (same as training script uses)
    idx_to_char = mappings.get('idx_to_char', {})
    
    # Exact same logic as app_arabic.py decode_ctc():
    # Skip blanks (0) and consecutive duplicates
    decoded_chars = []
    prev_idx = -1
    
    for idx in pred_indices:
        # Skip blank (0) and consecutive duplicates (same as training code)
        if idx != 0 and idx != prev_idx:
            char = idx_to_char.get(idx, '')
            if char:  # Only add non-empty characters
                decoded_chars.append(char)
        prev_idx = idx
    
    text = ''.join(decoded_chars)
    return text if text else "(لا نص معترف به)"

def predict_arabic_text(image, model, mappings, extract_lines=True):
    """Predict Arabic text from image"""
    if extract_lines:
        # Extract individual lines from document
        line_images = extract_arabic_text_lines(image)
        
        if len(line_images) == 0:
            return "(لم يتم اكتشاف نص)", None
        
        # Process each line
        all_text = []
        first_preprocessed = None
        
        for idx, line_img in enumerate(line_images):
            # Normalize the line image
            line_normalized_img = normalize_arabic_line_image(line_img)
            
            # Resize to model input
            line_resized = cv2.resize(line_normalized_img, (200, 32))
            
            # Store first one for display
            if idx == 0:
                first_preprocessed = line_resized
            
            # Normalize to 0-1 (ensure float32)
            line_normalized = (line_resized / 255.0).astype(np.float32)
            line_final = line_normalized.reshape(1, 32, 200, 1)
            
            # Predict
            try:
                predictions = model.predict(line_final, verbose=0)
                
                # Get actual number of classes from model output
                actual_num_classes = predictions.shape[-1]
                
                # Adjust mappings if model has different number of classes
                # Model might have 69 classes (chars only) or 70 (chars + blank)
                if actual_num_classes == 69:
                    # Model uses 0-68, where 0 might be blank or first char
                    # Try both interpretations
                    text = decode_arabic_predictions_flexible(predictions, mappings, num_classes=actual_num_classes)
                elif actual_num_classes == 70:
                    # Model uses 0-69, where 0 is blank
                    text = decode_arabic_predictions(predictions, mappings['num_to_char'])
                else:
                    # Try flexible decoding anyway
                    text = decode_arabic_predictions_flexible(predictions, mappings, num_classes=actual_num_classes)
            except Exception as e:
                text = f"(خطأ في التنبؤ: {str(e)})"
            text = text.strip()
            
            # Filter out garbage
            if text and len(set(text)) > 1:
                all_text.append(text)
            elif text and len(text) > 2:
                all_text.append(text)
        
        # Join all lines (Arabic is RTL, but we display as-is)
        full_text = '\n'.join(all_text) if all_text else "(لم يتم اكتشاف نص صالح)"
        
        return full_text, first_preprocessed
    else:
        # Single line mode
        img_processed, img_display = preprocess_arabic_image(image)
        try:
            predictions = model.predict(img_processed, verbose=0)
            actual_num_classes = predictions.shape[-1]
            
            # Use appropriate decoder based on model class count
            if actual_num_classes == 70:
                text = decode_arabic_predictions(predictions, mappings['num_to_char'])
            else:
                text = decode_arabic_predictions_flexible(predictions, mappings, num_classes=actual_num_classes)
        except Exception as e:
            text = f"(خطأ في التنبؤ: {str(e)})"
        return text, img_display

def main():
    # Header
    st.title("🕌 Arabic OCR Recognition System")
    st.markdown("### اقرأ النصوص العربية من الصور | Read Arabic Text from Images")
    
    # Load Arabic model
    with st.spinner("جار تحميل النموذج... Loading model..."):
        arabic_model, mappings, error = load_arabic_model()
    
    if error:
        st.error(f"❌ {error}")
        st.info("💡 Train the Arabic OCR model first: `python app_arabic.py`")
        return
    
    st.success("✅ تم تحميل النموذج! Model loaded! Ready for Arabic text recognition.")
    
    # Mode selector
    mode = st.radio(
        "وضع المعالجة | Processing Mode:",
        ["📄 متعدد الأسطر (استخراج تلقائي) | Multi-line (Auto-extract)", 
         "📝 سطر واحد | Single line"],
        index=0,
        help="Multi-line mode automatically extracts and processes each line separately"
    )
    extract_lines = "Multi-line" in mode
    
    # File uploader
    uploaded_file = st.file_uploader(
        "اختر صورة... | Choose an image...",
        type=['png', 'jpg', 'jpeg', 'bmp'],
        help="Upload Arabic document or text image"
    )
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.header("📤 الصورة الأصلية | Original Image")
                st.image(image, caption="Arabic Document", use_container_width=True)
            
            with col2:
                st.header("📝 النص المعترف به | Recognized Text")
                
                with st.spinner("🔍 جار التحليل... Analyzing..."):
                    recognized_text, processed_img = predict_arabic_text(
                        image, arabic_model, mappings, extract_lines=extract_lines
                    )
                    
                    if recognized_text and recognized_text not in ["(لم يتم اكتشاف نص)", "(لم يتم اكتشاف نص صالح)"]:
                        # Display Arabic text with RTL direction
                        st.markdown("#### النص الكامل | Full Text:")
                        st.markdown(f'<div class="arabic-text">{recognized_text}</div>', unsafe_allow_html=True)
                        
                        # Also show in code block for easy copying
                        st.code(recognized_text, language=None)
                        
                        # Count lines and characters
                        num_lines = len(recognized_text.split('\n'))
                        num_chars = len(recognized_text.replace('\n', ''))
                        st.success(f"✅ تم اكتشاف {num_lines} أسطر، {num_chars} حرف | Detected {num_lines} lines, {num_chars} characters")
                    else:
                        st.warning("⚠️ لم يتم اكتشاف نص - جرب تحسين جودة الصورة | No text detected - try improving image quality")
            
            if processed_img is not None:
                with st.expander("🔬 عرض الصورة المعالجة | View Preprocessed Image"):
                    st.image(processed_img, caption="First line (32x200 grayscale)", use_container_width=True)
                    st.caption("هذا يوضح كيف تتم معالجة السطر الأول قبل التعرف الضوئي | This shows how the first text line is processed before OCR")
        
        except Exception as e:
            st.error(f"خطأ | Error: {str(e)}")
            import traceback
            with st.expander("تفاصيل الخطأ | Show error details"):
                st.code(traceback.format_exc())
    else:
        st.info("📤 ارفع صورة وثيقة عربية لاستخراج النص! | Upload an Arabic document image to extract text!")
        
        st.markdown("### 💡 نصائح | Tips:")
        st.markdown("""
        **للحصول على أفضل النتائج | For Best Results:**
        - **وضع متعدد الأسطر | Multi-line mode:** أفضل للوثائق والفواتير | Best for documents and invoices
        - **وضع سطر واحد | Single line mode:** أفضل لسطر واحد أو لوحات | Best for single lines or plates
        - **جودة الصورة | Image quality:** صور واضحة ومضاءة جيداً | Clear, well-lit images
        - **الاتجاه | Orientation:** يجب أن يكون النص أفقياً | Text should be horizontal
        
        **يدعم | Supports:**
        - ✅ الحروف العربية (أ-ي) | Arabic letters
        - ✅ الأرقام العربية (٠-٩) | Arabic-Indic numerals
        - ✅ الأرقام الإنجليزية (0-9) | English numbers
        - ✅ علامات الترقيم | Punctuation
        """)
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ حول النظام | About System")
        st.markdown("""
        هذا التطبيق يستخدم **نموذج CRNN** للتعرف على النصوص العربية:
        
        This app uses a **CRNN model** for Arabic text recognition:
        
        **المميزات | Features:**
        - ✅ تعرف على النصوص العربية | Arabic text recognition
        - ✅ دعم من اليمين لليسار | Right-to-left support
        - ✅ استخراج متعدد الأسطر | Multi-line extraction
        - ✅ معالجة تلقائية للصور | Automatic image processing
        
        **البنية | Architecture:**
        - CNN (استخراج الميزات) | Feature extraction
        - RNN/LSTM (قراءة التسلسل) | Sequence reading
        - دعم ثنائي الاتجاه | Bidirectional support
        """)
        
        st.header("🚀 البدء السريع | Quick Start")
        st.markdown("""
        **تدريب النموذج | Train Model:**
        ```
        python app_arabic.py
        ```
        
        **تشغيل التطبيق | Run App:**
        ```
        streamlit run app_arabic_streamlit.py
        ```
        """)
        
        st.header("📊 معلومات النموذج | Model Info")
        if mappings:
            num_chars = len(mappings.get('characters', ''))
            st.markdown(f"""
            - **عدد الأحرف | Characters:** {num_chars}
            - **حجم الصورة | Image Size:** 32x200 pixels
            - **البنية | Architecture:** CNN + Bidirectional LSTM
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Built with ❤️ using TensorFlow & Streamlit | نظام التعرف الضوئي على النصوص العربية</p>
        <p>Train model: <code>python app_arabic.py</code> | View code: <code>app_arabic_streamlit.py</code></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

