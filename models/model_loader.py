import streamlit as st
import torch
from rembg import new_session
from torchvision.models import (
    resnet50,
    ResNet50_Weights,
    vit_b_16,
    ViT_B_16_Weights,
)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_resnet_model(device):
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.eval()
    model.to(device)
    return model, weights.transforms(), weights.meta["categories"]


@st.cache_resource
def load_vit_model(device):
    weights = ViT_B_16_Weights.DEFAULT
    model = vit_b_16(weights=weights)
    model.eval()
    model.to(device)
    return model, weights.transforms(), weights.meta["categories"]


@st.cache_resource
def load_rembg_session():
    # Daha önce kullanılan hafif Silueta modeli korunuyor.
    return new_session("silueta")
