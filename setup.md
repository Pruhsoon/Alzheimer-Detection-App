# Alzheimer's Disease Prediction App - Setup Guide

This guide will help you set up and run the Alzheimer's Disease Prediction application locally.

## Prerequisites

- Python 3.8 or higher
- Git (for cloning the repository)
- pip (Python package installer)

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/Pruhsoon/Alzheimer-Detection-App.git
cd Alzheimer-Detection-App
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install streamlit torch torchvision pillow scikit-learn pandas numpy safetensors
```

### 4. Download Model Files

The model files are not included in the repository due to their large size. You'll need to obtain:

1. **MRI Model**: `models/mri_model.safetensors` (ResNet-50 weights)
2. **Clinical Model**: `models/best_random_forest_clinical_model.pkl` (Random Forest classifier)

Place these files in the `models/` directory.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## Application Features

### Two-Page Interface

1. **Landing Page**: Educational content about Alzheimer's disease and the prediction system
2. **Prediction Page**: Interactive interface for making predictions

### Supported Prediction Models

#### 1. MRI-Based Models
- **Vision Transformer (ViT)**: State-of-the-art transformer architecture for brain scan analysis
- **ResNet CNN**: Convolutional neural network for image pattern recognition

#### 2. Blood Biomarker Model
Analyzes blood test results for Alzheimer's biomarkers:
- AB42 (Amyloid Beta 42)
- AB40 (Amyloid Beta 40)
- PTAU (Phosphorylated Tau)
- NFL (Neurofilament Light)
- GFAP (Glial Fibrillary Acidic Protein)

#### 3. Clinical Model
Combines genetic and cognitive assessment data:
- APOE Genotype (2/2, 2/3, 3/3, 3/4, 4/4)
- Cognitive Domain Scores (0.0-3.0 scale):
  - CDMEMORY (Memory)
  - CDORIENT (Orientation)
  - CDJUDGE (Judgment)
  - CDCOMMUN (Communication)
  - CDHOME (Home/Hobbies)

## Usage Instructions

1. Navigate to the application in your browser
2. Click "Start Prediction" on the landing page
3. Select your preferred diagnostic method
4. Provide the required input data:
   - Upload MRI images (JPG, PNG, JPEG format)
   - Enter blood biomarker values
   - Fill in clinical/genetic information
5. Click "Predict" to get results

## Project Structure

```
Alzheimer-Detection-App/
├── app.py                 # Main Streamlit application
├── setup.md              # This setup guide
├── .gitignore            # Git ignore file
├── models/               # Model files directory
│   ├── mri_model.safetensors          # MRI prediction model
│   ├── best_random_forest_clinical_model.pkl  # Clinical prediction model
│   ├── mri_config.json                # MRI model configuration
│   ├── mri_preprocessor_config.json   # MRI preprocessing configuration
│   └── clinical_data_desc.txt         # Clinical model data description
├── actual model files/   # Original notebook files
│   ├── BloodBiomarkerNB.ipynb
│   ├── resnet_namak_cnn.ipynb
│   └── vit_finetuning_(1).ipynb
└── venv/                 # Virtual environment (gitignored)
```

## Troubleshooting

### Common Issues

1. **Module not found errors**: Make sure your virtual environment is activated and all dependencies are installed

2. **Model loading errors**: Verify that all required model files are in the `models/` directory

3. **Port already in use**: Streamlit will automatically use the next available port, or you can specify a port:
   ```bash
   streamlit run app.py --server.port 8502
   ```

4. **CUDA errors**: If you don't have a compatible GPU, PyTorch will automatically use CPU mode

### Getting Help

If you encounter issues not covered in this guide, please check:
- The console output for specific error messages
- Ensure all prerequisites are met
- Verify your Python version is 3.8 or higher

## Development Notes

- The application uses session state for navigation between pages
- All models are loaded on-demand when predictions are made
- Input validation is performed before processing
- Results are displayed with clear success/error messaging

## Contributing

To contribute to this project:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is for educational and research purposes.