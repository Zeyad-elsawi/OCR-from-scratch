# 🖋️ OCR – Crops & Predictions

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-CRNN-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-Detection-00A86B)](https://github.com/JaidedAI/EasyOCR)

This project provides **Optical Character Recognition (OCR)** for receipts and documents in **English** and **Arabic**. It uses **EasyOCR** for text detection (finding regions in the image) and **custom CRNN models** (PyTorch) for recognition. The Streamlit app lets you upload an image and see each detected crop alongside its predicted text.

### 🎬 Video Preview

**[▶ Watch OCR preview](https://drive.google.com/file/d/1e5_p96dY1MHegLz4kvmcaBhRUtw7bcWq/view?usp=sharing)** — See the app in action (upload, crops, and predictions).

-----

## 🌟 Key Features

  - **📄 Dual Pipelines**: Choose **English (Receipt)** or **Arabic** — each uses its own CRNN and preprocessing.
  - **🔍 Detection + Recognition**: EasyOCR finds text regions; your trained CRNN reads the text in each crop.
  - **🖼️ Crops & Predictions**: The web app shows the original image, then every crop with its prediction side-by-side.
  - **🖥️ Simple UI**: Streamlit interface: upload image, pick pipeline, view crops and extracted text.
  - **📥 Full Text**: Expandable “full extracted text” view for all predictions in order.

-----

## ⚙️ How It Works: The OCR Pipeline

The app does not run OCR on the whole image at once. It first **detects** where text is (EasyOCR), **crops** each region, then **recognizes** the text in each crop with your trained CRNN. You get both the crops and the prediction for each one.

Here is a visual overview of the workflow:

```mermaid
graph TD
    A[📷 Upload Image] -->|1. Detect| B[EasyOCR readtext];
    B -->|2. Bounding Boxes| C[Sort top-to-bottom];
    C -->|3. Crop each region| D[Crop 1, Crop 2, ...];
    D -->|4. Preprocess| E[Resize & pad];
    E -->|5. CRNN forward| F[🤖 PyTorch CRNN];
    F -->|6. Decode CTC| G[Prediction per crop];
    G -->|7. Display| H[🖼️ Crops + Predictions];
```

**Step-by-Step Breakdown:**

1.  **Upload & Detect**: You upload an image. EasyOCR runs text detection and returns bounding boxes for each text region.
2.  **Sort & Crop**: Boxes are sorted top-to-bottom. Each region is cropped from the image (these are the “crops” you see).
3.  **Preprocess**: Each crop is resized and padded to the size the CRNN was trained on (e.g. 32×200 for English, 32×280 for Arabic), with the same logic as in `app_rnn.py` and `script.py`.
4.  **Recognize**: The preprocessed crop is passed through the corresponding CRNN model (English or Arabic). The output is decoded with a CTC greedy decoder into a text string.
5.  **Display**: The Streamlit app shows the original image, then a grid of crops with the predicted text under each crop, plus an optional “full extracted text” view.

-----

## 🛠️ Tech Stack

  - **Frontend**: [Streamlit](https://streamlit.io/)
  - **Detection**: [EasyOCR](https://github.com/JaidedAI/EasyOCR)
  - **Recognition**: [PyTorch](https://pytorch.org/) (CRNN with CTC)
  - **Computer Vision**: [OpenCV](https://opencv.org/) (preprocessing, crops)
  - **Data / Training**: [TensorFlow/Keras](https://www.tensorflow.org/) (other app modes), [Kaggle Hub](https://github.com/Kaggle/kagglehub) (datasets)

-----

## 🏁 Getting Started

Follow these instructions to set up and run the project on your local machine.

### Prerequisites

  - Python 3.9+
  - Git for cloning the repository.

### Installation & Setup

**1. Clone the Repository**

```bash
git clone <https://github.com/Zeyad-elsawi/OCR-from-scratch>
cd OCR
```

**2. Create and Activate a Virtual Environment**  
This keeps your project dependencies isolated.

```bash
# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
.\venv\Scripts\activate
```

**3. Install Dependencies**

```bash
pip install -r requirements.txt
```

**4. (Optional) Train the Models**

The Streamlit app expects trained weights:

- **English (Receipt)**: run `app_rnn.py` to train and produce `best_crnn.pth`.
- **Arabic**: run `script.py` to train and produce `arabic_real_crnn.pth`.

If a weight file is missing, the app will show a short message and suggest training the corresponding script first.

### Run the Application

Once the setup is complete, run the Streamlit app:

```bash
streamlit run app_rnn_streamlit.py
```

Your browser should open to the application URL (e.g. `http://localhost:8501`). Choose **English (Receipt – app_rnn)** or **Arabic (script)**, upload an image, and view the crops with their predictions.

-----

## 📂 Project Structure

```
OCR/
├── 📄 README.md
├── 📋 requirements.txt
├── 📜 app_arabic_streamlit.py
├── 📜 app_rnn.py
├── 📜 arabic.py
├── 📦 arabic_char_mappings.pkl
├── 🔤 arabic_font.ttf
├── 🧾 arabic_real_crnn.pth
├── 🖼️ arabic_training_history.png
├── 🧾 best_crnn.pth
├── 🔤 Cairo-Regular.ttf
├── 📦 char_mappings.pkl
├── 🔤 Tajawal-Regular.ttf
├── 📁 arabic_real_data/
│   ├── images/
│   └── labels.txt
├── 📁 sroie_local/
│   ├── img/
│   ├── entities/
│   ├── labels/
│   ├── line_crops/
│   │   ├── img/
│   │   └── labels.csv
│   ├── debug_lines/
│   └── easyocr_debug/
└── 📁 SROIE2019/
    ├── train/
    ├── test/
    └── layoutlm-base-uncased/
```

-----

## 📝 License & Credits

**Datasets**: SROIE (receipts), Arabic OCR datasets via Kaggle.  
**Frameworks**: PyTorch, TensorFlow, EasyOCR, Streamlit.  
**Educational use**: Free to use and modify.

---

**Happy building! 🚀**
