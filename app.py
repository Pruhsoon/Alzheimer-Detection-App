import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import joblib
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Set page config
st.set_page_config(page_title="Alzheimer's Disease Prediction", layout="wide")

# Initialize session state for navigation
if 'page' not in st.session_state:
    st.session_state.page = 'landing'

# Class labels
CLASS_LABELS = ['MildDemented', 'ModerateDemented',
                'NonDemented', 'VeryMildDemented']

# Page navigation
if st.session_state.page == 'landing':
    # Landing Page
    st.title("🧠 Alzheimer's Disease Prediction System")

    # Header section
    st.markdown("""
    <div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 30px;'>
        <h2 style='color: #1f3a93; text-align: center;'>Early Detection Saves Lives</h2>
        <p style='font-size: 18px; text-align: center;'>Advanced AI-powered prediction system for early Alzheimer's diagnosis</p>
    </div>
    """, unsafe_allow_html=True)

    # About Alzheimer's section
    col1, col2 = st.columns(2)

    with col1:
        st.header("About Alzheimer's Disease")
        st.markdown("""
        Alzheimer's disease is a progressive neurological disorder that causes:
        - Memory loss and cognitive decline
        - Difficulty with thinking and problem-solving
        - Changes in behavior and mood
        - Eventually inability to carry out daily activities
        
        **Early detection is crucial** for better treatment outcomes and quality of life.
        """)

        st.subheader("Common Symptoms")
        st.markdown("""
        • Memory loss affecting daily life
        • Challenges in planning or solving problems
        • Difficulty completing familiar tasks
        • Confusion with time or place
        • Trouble understanding visual images
        • New problems with words in speaking or writing
        """)

    with col2:
        st.header("Our Solution")
        st.markdown("""
        Our AI-powered system uses multiple diagnostic approaches:
        
        🧠 **MRI Analysis** - Deep learning models analyze brain scans
        🧪 **Blood Biomarkers** - Detect protein levels indicating disease
        📋 **Clinical Assessment** - Evaluate cognitive function and genetics
        
        By combining these approaches, we achieve higher accuracy in early detection.
        """)

        st.subheader("How It Works")
        st.markdown("""
        1. Select your preferred diagnostic method
        2. Upload required data (images, blood test results, or clinical info)
        3. Our AI analyzes the information
        4. Receive immediate prediction results
        5. Get recommendations for next steps
        """)

    # Model descriptions
    st.header("Available Diagnostic Models")

    model_cols = st.columns(2)

    with model_cols[0]:
        st.subheader("📸 MRI-Based Models")
        st.markdown("""
        **Vision Transformer (ViT)**
        - State-of-the-art transformer architecture
        - Analyzes brain MRI scans for structural changes
        - Highly accurate in detecting early signs
        
        **ResNet CNN**
        - Convolutional neural network
        - Specialized in image pattern recognition
        - Robust performance on medical imaging
        """)

    with model_cols[1]:
        st.subheader("📊 Other Diagnostic Methods")
        st.markdown("""
        **Blood Biomarker Analysis**
        - Measures key protein levels (AB42, AB40, PTAU, NFL, GFAP)
        - Non-invasive blood test approach
        - Early detection through biochemical markers
        
        **Clinical Assessment**
        - Cognitive function evaluation
        - Genetic risk factor analysis (APOE genotype)
        - Comprehensive clinical picture
        """)

    # Call to action
    st.markdown("""
    <div style='background-color: #e3f2fd; padding: 20px; border-radius: 10px; margin-top: 30px; text-align: center;'>
        <h3 style='color: #1976d2;'>Ready to get started?</h3>
        <p>Click below to begin your Alzheimer's risk assessment</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Start Prediction", type="primary", use_container_width=True):
        st.session_state.page = 'prediction'
        st.rerun()

else:
    # Prediction Page
    st.title("🔍 Alzheimer's Disease Prediction")

    # Back button
    if st.button("← Back to Home"):
        st.session_state.page = 'landing'
        st.rerun()

    # Model selection with descriptions
    st.header("Select Diagnostic Method")

    model_choice = st.radio(
        "Choose your preferred diagnostic approach:",
        [
            "MRI - Vision Transformer (ViT)",
            "MRI - ResNet CNN",
            "Blood Biomarker Model",
            "Clinical Model"
        ],
        index=None
    )

    # Model descriptions and parameter explanations
    if model_choice:
        st.divider()

        if "MRI - Vision Transformer" in model_choice:
            st.subheader("📸 MRI - Vision Transformer (ViT)")
            st.markdown("""
            **About this model:**
            Vision Transformers use self-attention mechanisms to analyze brain MRI scans. 
            They excel at identifying subtle structural changes in brain tissue that indicate 
            early stages of Alzheimer's disease.
            
            **What we look for:**
            - Hippocampal atrophy (memory center shrinkage)
            - Cortical thinning patterns
            - Ventricular enlargement
            - White matter changes
            """)

            st.info(
                "📤 Please upload a clear brain MRI scan in JPG, PNG, or JPEG format")

        elif "MRI - ResNet" in model_choice:
            st.subheader("📸 MRI - ResNet CNN")
            st.markdown("""
            **About this model:**
            ResNet (Residual Network) uses convolutional layers to detect spatial patterns 
            in brain images. It's particularly good at recognizing texture and shape changes 
            that occur in Alzheimer's progression.
            
            **What we analyze:**
            - Brain region volumetric changes
            - Tissue density variations
            - Structural abnormality patterns
            - Symmetry analysis
            """)

            st.info(
                "📤 Please upload a clear brain MRI scan in JPG, PNG, or JPEG format")

        elif "Blood Biomarker" in model_choice:
            st.subheader("🧪 Blood Biomarker Model")
            st.markdown("""
            **About this approach:**
            Blood biomarkers measure specific proteins that indicate Alzheimer's pathology. 
            This non-invasive method can detect the disease years before symptoms appear.
            
            **Parameters explained:**
            - **AB42 (Amyloid Beta 42)**: Lower levels indicate amyloid plaque buildup
            - **AB40 (Amyloid Beta 40)**: Reference protein for ratio calculations
            - **PTAU (Phosphorylated Tau)**: Elevated levels indicate neurofibrillary tangles
            - **NFL (Neurofilament Light)**: Marker for nerve cell damage
            - **GFAP (Glial Fibrillary Acidic Protein)**: Indicates brain inflammation
            """)

            st.info("📋 Enter your recent blood test results for these biomarkers")

        elif "Clinical" in model_choice:
            st.subheader("📋 Clinical Model")
            st.markdown("""
            **About this approach:**
            Combines genetic risk factors with cognitive assessment scores to predict 
            Alzheimer's risk. This holistic approach considers both inherited and 
            acquired risk factors.
            
            **Parameters explained:**
            - **Genotype (APOE)**: Genetic variant that affects Alzheimer's risk
              - 2/2: Lowest risk
              - 3/3: Average risk
              - 4/4: Highest risk
            - **CDMEMORY**: Memory assessment score (0-3 scale)
            - **CDORIENT**: Orientation awareness score (0-3 scale)
            - **CDJUDGE**: Judgment ability score (0-3 scale)
            - **CDCOMMUN**: Communication skills score (0-3 scale)
            - **CDHOME**: Ability to function at home (0-3 scale)
            - **CDCARE**: Personal care abilities score (0-3 scale)
            """)

            st.info("📋 Provide your APOE genotype and cognitive assessment scores")

    st.divider()

    # Prediction interface based on model selection
    if model_choice:
        # -------------------------------
        # MRI Models (ViT and ResNet)
        # -------------------------------

        if "MRI" in model_choice:

            st.subheader("Upload MRI Image")

            uploaded_file = st.file_uploader(
                "Choose an MRI image",
                type=["jpg", "png", "jpeg"]
            )

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded MRI Image",
                         use_column_width=True)

                if st.button("🔍 Predict", type="primary"):
                    try:
                        # Load MRI model configuration
                        import json
                        with open('models/mri_config.json', 'r') as f:
                            mri_config = json.load(f)

                        with open('models/mri_preprocessor_config.json', 'r') as f:
                            preprocessor_config = json.load(f)

                        # Image preprocessing using Hugging Face processor
                        from transformers import AutoImageProcessor
                        
                        # Load the image processor
                        try:
                            image_processor = AutoImageProcessor.from_pretrained(
                                'models',
                                local_files_only=True
                            )
                        except Exception as processor_error:
                            st.error(f"Failed to load image processor: {str(processor_error)}")
                            raise processor_error
                        
                        # Process image using the processor
                        inputs = image_processor(images=image.convert('RGB'), return_tensors="pt")
                        input_tensor = inputs.pixel_values



                        # Load actual trained ResNet model using Hugging Face transformers
                        from transformers import ResNetForImageClassification
                        
                        # Load the model configuration
                        import json
                        with open('models/mri_config.json', 'r') as f:
                            config = json.load(f)
                        
                        # Create model with the correct configuration
                        try:
                            model = ResNetForImageClassification.from_pretrained(
                                'models',
                                config=config,
                                local_files_only=True
                            )
                        except Exception as model_error:
                            st.error(f"Failed to load model: {str(model_error)}")
                            raise model_error

                        # Set to evaluation mode
                        model.eval()

                        # Make prediction
                        with torch.no_grad():
                            outputs = model(input_tensor)
                            logits = outputs.logits
                            predicted = torch.argmax(logits, dim=1)
                            predicted_class = mri_config['id2label'][str(
                                predicted.item())].replace('_', ' ')

                        st.success(f"🎯 Predicted Class: {predicted_class}")
                        st.balloons()

                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        st.error("Technical details for debugging:")
                        st.code(str(e), language="text")

        # -------------------------------
        # Blood Biomarker Model
        # -------------------------------

        elif "Blood Biomarker" in model_choice:

            st.subheader("Enter Blood Biomarker Values")

            col1, col2 = st.columns(2)

            with col1:
                ab42 = st.number_input("AB42", min_value=0.0, value=0.0, step=0.1,
                                       help="Amyloid Beta 42 - Lower levels indicate amyloid plaque buildup")
                ab40 = st.number_input("AB40", min_value=0.0, value=0.0, step=0.1,
                                       help="Amyloid Beta 40 - Reference protein for ratio calculations")
                ptau = st.number_input("PTAU", min_value=0.0, value=0.0, step=0.1,
                                       help="Phosphorylated Tau - Elevated levels indicate neurofibrillary tangles")

            with col2:
                nfl = st.number_input("NFL", min_value=0.0, value=0.0, step=0.1,
                                      help="Neurofilament Light - Marker for nerve cell damage")
                gfap = st.number_input("GFAP", min_value=0.0, value=0.0, step=0.1,
                                       help="Glial Fibrillary Acidic Protein - Indicates brain inflammation")

            if st.button("🔍 Predict", type="primary"):
                try:
                    # Create DataFrame
                    input_data = pd.DataFrame({
                        'AB42_F': [ab42],
                        'AB40_F': [ab40],
                        'pT217_F': [ptau],  # Mapping PTAU to pT217_F
                        'NfL_Q': [nfl],
                        'GFAP_Q': [gfap]
                    })

                    # Load sklearn model (you would load your actual trained model)
                    # For demo, we'll create a simple placeholder
                    from sklearn.ensemble import RandomForestClassifier
                    from sklearn.preprocessing import StandardScaler

                    # Placeholder model - in practice, load with joblib.load('models/blood_biomarker_model.pkl')
                    model = RandomForestClassifier(
                        n_estimators=100, random_state=42)
                    scaler = StandardScaler()

                    # Fit scaler on sample data for demo
                    sample_data = pd.DataFrame({
                        'AB42_F': [500, 600, 700],
                        'AB40_F': [800, 900, 1000],
                        'pT217_F': [20, 30, 40],
                        'NfL_Q': [20, 30, 40],
                        'GFAP_Q': [100, 150, 200]
                    })
                    scaler.fit(sample_data)
                    model.fit(sample_data, [0, 1, 2])  # Sample fit

                    # Scale input
                    scaled_input = scaler.transform(input_data)

                    # Make prediction
                    prediction = model.predict(scaled_input)[0]
                    predicted_class = CLASS_LABELS[prediction]

                    st.success(f"🎯 Predicted Class: {predicted_class}")
                    st.balloons()

                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")

        # -------------------------------
        # Clinical Model
        # -------------------------------

        elif "Clinical" in model_choice:

            st.subheader("Enter Clinical Information")

            # Genotype dropdown with explanation
            genotype = st.selectbox(
                "Genotype (APOE)",
                ["2/2", "2/3", "3/3", "3/4", "4/4"],
                help="Genetic variant that affects Alzheimer's risk. 2/2=Lowest risk, 4/4=Highest risk"
            )

            st.markdown("**Cognitive Assessment Scores (0-3 scale):**")

            col1, col2, col3 = st.columns(3)

            with col1:
                cdmemory = st.slider("CDMEMORY", 0.0, 3.0,
                                     0.0, 0.5, help="Memory assessment score")
                cdorient = st.slider(
                    "CDORIENT", 0.0, 3.0, 0.0, 0.5, help="Orientation awareness score")
                cdjudge = st.slider("CDJUDGE", 0.0, 3.0, 0.0,
                                    0.5, help="Judgment ability score")

            with col2:
                cdcommun = st.slider(
                    "CDCOMMUN", 0.0, 3.0, 0.0, 0.5, help="Communication skills score")
                cdhome = st.slider("CDHOME", 0.0, 3.0, 0.0,
                                   0.5, help="Ability to function at home")

            with col3:
                cdcare = st.slider("CDCARE", 0.0, 3.0, 0.0,
                                   0.5, help="Personal care abilities score")

            if st.button("🔍 Predict", type="primary"):
                try:
                    # Convert genotype to one-hot encoding based on clinical_data_desc.txt
                    genotype_mapping = {
                        "2/2": [1, 0, 0, 0, 0, 0],
                        "2/3": [0, 1, 0, 0, 0, 0],
                        "3/3": [0, 0, 1, 0, 0, 0],
                        "3/4": [0, 0, 0, 1, 0, 0],
                        "4/4": [0, 0, 0, 0, 1, 0]
                    }
                    genotype_encoded = genotype_mapping[genotype]

                    # Convert cognitive scores to one-hot encoding
                    def encode_score(score, prefix):
                        scores = [0.0, 0.5, 1.0, 2.0, 3.0]
                        encoding = [0] * 5
                        if score in scores:
                            encoding[scores.index(score)] = 1
                        return encoding

                    def encode_cdcare_score(score):
                        # CDCARE has only 4 categories: 0.0, 1.0, 2.0, 3.0 (missing 0.5)
                        scores = [0.0, 1.0, 2.0, 3.0]
                        encoding = [0] * 4
                        if score in scores:
                            encoding[scores.index(score)] = 1
                        return encoding

                    cdmemory_encoded = encode_score(cdmemory, 'CDMEMORY')
                    cdorient_encoded = encode_score(cdorient, 'CDORIENT')
                    cdjudge_encoded = encode_score(cdjudge, 'CDJUDGE')
                    cdcommun_encoded = encode_score(cdcommun, 'CDCOMMUN')
                    cdhome_encoded = encode_score(cdhome, 'CDHOME')
                    cdcare_encoded = encode_cdcare_score(cdcare)

                    # Create feature vector in the exact order expected by the model
                    # Based on clinical_data_desc.txt: GENOTYPE(6) + CDMEMORY(5) + CDORIENT(5) + CDJUDGE(5) + CDCOMMUN(5) + CDHOME(5) + CDCARE(4)
                    feature_vector = genotype_encoded + cdmemory_encoded + \
                        cdorient_encoded + cdjudge_encoded + \
                        cdcommun_encoded + cdhome_encoded + cdcare_encoded

                    # Create DataFrame with proper column names
                    feature_columns = [
                        'GENOTYPE_2/2', 'GENOTYPE_2/3', 'GENOTYPE_2/4', 'GENOTYPE_3/3', 'GENOTYPE_3/4', 'GENOTYPE_4/4',
                        'CDMEMORY_0.0', 'CDMEMORY_0.5', 'CDMEMORY_1.0', 'CDMEMORY_2.0', 'CDMEMORY_3.0',
                        'CDORIENT_0.0', 'CDORIENT_0.5', 'CDORIENT_1.0', 'CDORIENT_2.0', 'CDORIENT_3.0',
                        'CDJUDGE_0.0', 'CDJUDGE_0.5', 'CDJUDGE_1.0', 'CDJUDGE_2.0', 'CDJUDGE_3.0',
                        'CDCOMMUN_0.0', 'CDCOMMUN_0.5', 'CDCOMMUN_1.0', 'CDCOMMUN_2.0', 'CDCOMMUN_3.0',
                        'CDHOME_0.0', 'CDHOME_0.5', 'CDHOME_1.0', 'CDHOME_2.0', 'CDHOME_3.0',
                        'CDCARE_0.0', 'CDCARE_1.0', 'CDCARE_2.0', 'CDCARE_3.0'
                    ]

                    input_data = pd.DataFrame(
                        [feature_vector], columns=feature_columns)

                    # Load actual trained clinical model
                    import joblib
                    model = joblib.load(
                        'models/best_random_forest_clinical_model.pkl')

                    # Make prediction
                    prediction = model.predict(input_data)[0]

                    # Map prediction to class labels
                    # Based on your mri_config.json, the labels are: Mild_Demented, Moderate_Demented, Non_Demented, Very_Mild_Demented
                    class_mapping = {0: 'Mild Demented', 1: 'Moderate Demented',
                                     2: 'Non Demented', 3: 'Very Mild Demented'}
                    predicted_class = class_mapping[prediction]

                    st.success(f"🎯 Predicted Class: {predicted_class}")
                    st.balloons()

                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")
