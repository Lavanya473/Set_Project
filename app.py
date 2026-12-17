import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import joblib
from pytorch_tabnet.tab_model import TabNetClassifier

# =====================================================================
# 1. CONFIGURATION & MAPPINGS
# =====================================================================
st.set_page_config(page_title="Tomato Disease Diagnostics", layout="wide")

idx_to_class = {
    0: 'Tomato_Bacterial_spot', 
    1: 'Tomato_Early_blight', 
    2: 'Tomato_Late_blight', 
    3: 'Tomato_Leaf_Mold', 
    4: 'Tomato_Septoria_leaf_spot', 
    5: 'Tomato_Spider_mites_Two_spotted_spider_mite', 
    6: 'Tomato__Target_Spot', 
    7: 'Tomato__Tomato_YellowLeaf__Curl_Virus', 
    8: 'Tomato__Tomato_mosaic_virus', 
    9: 'Tomato_healthy'
}

all_features = [
    'lower_canopy_affected_first', 'fruit_lesions_present', 'water_soaked_leaf_spots',
    'concentric_rings_in_lesions', 'plant_stunting_observed', 'white_fuzz_on_leaf_underside',
    'olive_velvet_mold_on_leaf_underside', 'black_specks_in_lesion_center',
    'scabby_raised_blisters_on_fruit', 'star_shaped_cracks_on_fruit',
    'mosaic_mottling_or_fern_leaf', 'severe_leaf_curling', 'whiteflies_present',
    'fine_webbing_present', 'yellow_pinpoint_stippling',
    'small_dark_spots_with_yellow_halos', 'leaves_wither_but_remain_attached',
    'overall_plant_healthy_and_vigorous'
]

response_mapping = {"No": 0, "Yes": 1, "Maybe": 2}

# =====================================================================
# 2. CACHED MODEL LOADING
# =====================================================================
@st.cache_resource
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Vision Transformer (with corrected Sequential Head)
    vit_model = models.vit_b_16(weights=None) 
    vit_model.heads = nn.Sequential(
        nn.Dropout(p=0.0), 
        nn.Linear(768, 10) 
    )
    vit_model.load_state_dict(torch.load('best_tomato_vit_b16.pth', map_location=device))
    vit_model.to(device)
    vit_model.eval()

    # 2. Load TabNet
    tabnet_model = TabNetClassifier()
    tabnet_model.load_model('tabnet_tomato_model.zip')

    # 3. Load Meta-Classifier
    meta_model = joblib.load('multimodal_meta_classifier.joblib')

    return vit_model, tabnet_model, meta_model, device

vit_clf, tabnet_clf, meta_clf, device = load_models()

# Standard ViT Image Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =====================================================================
# 3. USER INTERFACE
# =====================================================================
st.title("Multimodal Tomato Crop Diagnostics")
st.markdown("Upload a leaf image and provide agronomic observations for a fused diagnosis.")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Visual Scan")
    uploaded_image = st.file_uploader("Upload Tomato Leaf Image", type=["jpg", "png", "jpeg"])
    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert('RGB')
        st.image(image, caption="Uploaded Leaf", use_container_width=True)

with col2:
    st.header("2. Agronomic Symptoms")
    st.markdown("Select **Yes**, **No**, or **Maybe** for the following observations:")
    
    user_inputs = {}
    with st.form("agronomic_form"):
        for feature in all_features:
            readable_name = feature.replace('_', ' ').title()
            user_inputs[feature] = st.selectbox(readable_name, options=["No", "Yes", "Maybe"], index=0)
        
        submitted = st.form_submit_button("Run Multimodal Fusion")

# =====================================================================
# 4. INFERENCE EXECUTION
# =====================================================================
if submitted:
    if uploaded_image is None:
        st.error("Please upload an image before running the diagnostic.")
    else:
        with st.spinner('Fusing multimodal features...'):
            # --- VISION PIPELINE ---
            img_tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                vit_outputs = vit_clf(img_tensor)
                vit_probs = F.softmax(vit_outputs, dim=1).cpu().numpy() # Shape: (1, 10)

            # --- TABULAR PIPELINE ---
            encoded_features = [response_mapping[user_inputs[f]] for f in all_features]
            tab_array = np.array(encoded_features, dtype=np.int64).reshape(1, -1)
            tabnet_probs = tabnet_clf.predict_proba(tab_array) # Shape: (1, 10)

            # --- LATE FUSION PIPELINE ---
            fusion_input = np.hstack((vit_probs, tabnet_probs)) # Shape: (1, 20)
            final_pred_idx = meta_clf.predict(fusion_input)[0]
            final_probabilities = meta_clf.predict_proba(fusion_input)[0]
            confidence = final_probabilities[final_pred_idx] * 100
            
            diagnosis = idx_to_class[final_pred_idx]

        # =====================================================================
        # 5. RESULTS DISPLAY
        # =====================================================================
        st.divider()
        st.header("Diagnostic Results")
        
        if final_pred_idx == 9:
            st.success(f"**Diagnosis:** {diagnosis.replace('Tomato_', '').replace('_', ' ')} ({confidence:.1f}% Confidence)")
        else:
            st.error(f"**Diagnosis:** {diagnosis.replace('Tomato_', '').replace('_', ' ')} ({confidence:.1f}% Confidence)")

        # Display probability distribution chart
        st.subheader("Multimodal Probability Distribution")
        clean_class_names = [name.replace('Tomato_', '').replace('_', ' ') for name in idx_to_class.values()]
        prob_df = pd.DataFrame({
            "Disease": clean_class_names,
            "Confidence (%)": final_probabilities * 100
        }).set_index("Disease")
        st.bar_chart(prob_df)

        st.subheader("Modality Confidence Breakdown")
        vit_pred = clean_class_names[np.argmax(vit_probs)]
        tab_pred = clean_class_names[np.argmax(tabnet_probs)]
        
        st.write(f"- **Vision Model Only:** {vit_pred} ({np.max(vit_probs)*100:.1f}%)")
        st.write(f"- **Agronomic Model Only:** {tab_pred} ({np.max(tabnet_probs)*100:.1f}%)")
