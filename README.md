# Multimodal Search System: CLIP + Milvus (DiskANN)

This project implements a multimodal retrieval system capable of performing **Text-to-Image** and **Image-to-Text** searches. It leverages OpenAI's CLIP model for embedding generation and Milvus with the DiskANN index for efficient vector similarity search.

## 🚀 Features
- **Text-to-Image Search**: Input a descriptive sentence to find the most relevant images.
- **Image-to-Text Search**: Input an image filename (e.g., `animal.jpg`) to retrieve its semantic descriptions.
- **High Performance**: Uses DiskANN indexing for fast Approximate Nearest Neighbor (ANN) search.
- **Web Interface**: User-friendly UI built with Streamlit.

## 🛠️ Prerequisites
Before running the application, ensure you have the following installed:
- **Python 3.9+**
- **Conda** (recommended for environment management)
- **Docker & Docker Compose** (to run the Milvus standalone server)

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Azrakar/multimodal-search-clip.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME

2. **Create and activate the Conda environment:**
   conda create -n multimodal-search python=3.9
   conda activate multimodal-search
3. **Install dependencies:**
   pip install -r requirements.txt
4. **Start Milvus (Docker):**
   # Make sure you have the milvus-standalone docker-compose file in your directory
   docker-compose up -d

## 📂 Data & Path Configuration

    [!IMPORTANT]

    The application relies on specific file structures and paths. You must update the following paths in main.py if your local directory structure differs:

    Database Embeddings: Located in ./data/database/ (img_embeddings.npy and txt_embeddings.npy).

    Image/Text Files: The system looks for raw data in ./data/database/images/ and ./data/database/texts/.

    Query Images: Test images for Image-to-Text search should be placed in ./data/query/images/.
   In the code, verify the following variables:
      QUERY_PATH = "./data/query" # Path to your test images
      # Database paths in init_system()
      image_db = np.load("./data/database/img_embeddings.npy")
      text_db = np.load("./data/database/txt_embeddings.npy")

## 🖥️ Usage
   To launch the web interface, run:
      streamlit run main.py
   The application will be available at http://localhost:8501.

## 🏗️ Architecture
   1. Embedding Extraction: Uses CLIPModel (openai/clip-vit-base-patch32) to map images and text into a shared 512-dimensional vector space.
   2. Indexing: Milvus stores these vectors using a DiskANN index with Inner Product (IP) as the similarity metric.
   3. Retrieval: When a query is made, it is converted into an embedding and matched against the corresponding Milvus collection.