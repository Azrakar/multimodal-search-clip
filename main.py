import sys
import dataclasses
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import streamlit as st
import os
import numpy as np
import operator as op
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image


# Streamlit page configuration
st.set_page_config(page_title="Buscador Multimodal", layout="wide")

# ---System initialization---
@st.cache_resource
def init_system():
    print("Establishing conection and loading models...")
    connections.connect("default", host="localhost", port="19530")
    #Clear colections if they already exist for a clean start
    collection_names = ["image_collection", "text_collection"]
    for name in collection_names:
        if utility.has_collection(name):
            print(f"Borrando colección existente: {name}")
            utility.drop_collection(name)
    #Load embeddings
    image_db = np.load("./data/database/img_embeddings.npy")
    text_db = np.load("./data/database/txt_embeddings.npy")
    #Load model
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    #Schema Parameters for image database
    img_id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False)
    img_vec_field  = FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=512)
    img_schema = CollectionSchema(fields=[img_id_field, img_vec_field])
    img_col = Collection(name="image_collection", schema=img_schema)
    #Schema Parameters for text database
    txt_id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False)
    txt_vec_field  = FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=512)
    txt_schema = CollectionSchema(fields=[txt_id_field, txt_vec_field])
    txt_col = Collection(name="text_collection", schema=txt_schema)
    # DiskANN Index Build
    img_col.create_index(
        field_name="vec",
        index_params={"index_type": "DISKANN", "metric_type": "IP", "params": {}}
    )
    txt_col.create_index(
        field_name="vec",
        index_params={"index_type": "DISKANN", "metric_type": "IP", "params": {}}
    )
    #Inserting Data
    img_ids = list(range(len(image_db)))
    txt_ids = list(range(len(text_db)))
    txt_col.insert([txt_ids,text_db])
    img_col.insert([img_ids, image_db])
    #Load collections for the search
    txt_col.load()
    img_col.load()

    return model, processor, img_col, txt_col

# We load everything using the cached funtion
model, processor, img_col, txt_col = init_system()

#TODO:Change to use web interface for submission
# ---UI---
st.title("🔎 Multimodal Search with Image and Text")
st.write("Enter a phrase to search for images, or the name of an image (e.g., animal.jpg) to search for its description.")
QUERY_PATH = "./data/query"
query = st.text_input("Enter query:")
#Search 

if query:
    st.divider()
    #Image to text
    if(op.contains(query,".jpg")):
        img_path = os.path.join(QUERY_PATH, "images", query)
        if os.path.exists(img_path):
            img = Image.open(img_path)
            # Show query image on the webpage
            st.image(img, caption=f"Image of the query: {query}", width=300)
            with st.spinner('Extracting visual vector and searching in Milvus...'):
                query_input = processor(images=img, return_tensors="pt", padding=True)
                with torch.no_grad():
                    vision_outputs = model.vision_model(**query_input)
                    image_embeds = model.visual_projection(vision_outputs.pooler_output)
                vector = image_embeds.tolist()[0]
                res = txt_col.search(data=[vector], anns_field="vec", param={"search_list": 64}, limit=3, output_fields=[])

                st.subheader("Top 3 Descriptions found:")
                for hit in res[0]:
                    file_name = f"{hit.id:06d}.txt"
                    txt_path = f"./data/database/texts/{file_name}"
                    if os.path.exists(txt_path):
                        with open(txt_path, "r") as f:
                            # We show the text
                            st.info(f"**File {file_name}:** {f.read()}")
                    else:
                        st.error(f"Could not find the text in: {txt_path}")
        else:
            st.error(f"Could not find the image in the query folder: {img_path}")
    # Text-to-Image
    else:
        st.write(f"**Searching Images for:** '{query}'")
        with st.spinner('Extracting text vector and searching in Milvus...'):
            query_input = processor(text=query, return_tensors="pt", padding=True)
            with torch.no_grad():
                text_outputs = model.text_model(**query_input)
                text_embeds = model.text_projection(text_outputs.pooler_output)
            vector = text_embeds.tolist()[0]
            res = img_col.search(data=[vector], anns_field="vec", param={"search_list": 64}, limit=3, output_fields=[])
        st.subheader("Top 3 Images found:")
        cols = st.columns(3)
        for i, hit in enumerate(res[0]):
            file_name = f"{hit.id:06d}.jpg"
            img_res_path = f"./data/database/images/{file_name}"
            
            if os.path.exists(img_res_path):
                # Show the image
                cols[i].image(img_res_path, caption=f"Result {i+1} (ID: {hit.id})", use_container_width=True)
            else:
                cols[i].error(f"Image is missing: {img_res_path}")
