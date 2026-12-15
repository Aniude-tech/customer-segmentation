# Customer Segmentation and Behavioural Analytics

An interactive data analytics and machine learning application that analyses e-commerce transactions and groups customers according to their purchasing behaviour.

**Live Application:** [Customer Segmentation Dashboard](https://customer-segmentation-solution.streamlit.app)

## Project Overview

This project uses the Online Retail II dataset to analyse customer purchasing patterns and identify meaningful customer segments.

It applies unsupervised machine learning to group customers based on purchasing behaviour, helping businesses understand their customers, identify valuable customer groups and develop targeted marketing strategies.

## Key Features

- **Business Overview:** Displays key business performance indicators and sales trends.
- **Exploratory Data Analysis:** Examines customer behaviour, product performance, sales patterns and geographical distribution.
- **Customer Segmentation:** Applies K-Means clustering to identify groups of customers with similar purchasing behaviour.
- **Interactive Analysis:** Allows users to select different feature sets and adjust the number of clusters.
- **Cluster Evaluation:** Presents Silhouette Score, Davies-Bouldin Index and Calinski-Harabasz Index.
- **Customer Profiling:** Explores the characteristics and distribution of identified customer groups.
- **Geographical Analysis:** Visualises customer distribution across countries.
- **Data Export:** Allows users to download segmentation results.

## Methodology

The project follows these major stages:

1. Data loading and understanding.
2. Data cleaning and preprocessing.
3. Exploratory data analysis.
4. Customer-level feature engineering.
5. Feature transformation and standardisation.
6. K-Means clustering.
7. Model evaluation and customer profiling.
8. Interactive dashboard development.

### Feature Sets

Two feature representations are available:

**1. RFM Features**
- Recency
- Frequency
- Monetary Value

**2. RFM + Behavioural Features**
- Recency
- Frequency
- Monetary Value
- Average Purchase Interval
- Purchase Consistency
- Product Diversity
- Average Items per Order

K-Means performs clustering on the selected standardised features. Principal Component Analysis (PCA) is used only to project the results into two dimensions for visualisation.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, SciPy
- **Visualisation:** Plotly, Matplotlib, Seaborn
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Model Persistence:** Joblib

## Dataset

The project uses the [Online Retail II dataset](https://doi.org/10.24432/C5CG6D), obtained from the UCI Machine Learning Repository.

The dataset contains transactional records from a UK-based online retailer covering December 2009 to December 2011.

**Dataset citation:**

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

## Project Structure

```text
customer-segmentation/
│
├── backend/
│   ├── data/
│   │   └── processed/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── app.py
│   └── requirements.txt
│
├── reports/
│   └── figures/
│
├── .gitignore
└── README.md
```

## Running the Project Locally

**1. Clone the repository**

```bash
git clone https://github.com/Aniude-tech/customer-segmentation
cd customer-segmentation
```

**2. Set up the backend**

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

The backend API will be available at:

`http://127.0.0.1:8000`

**3. Set up the frontend**

Open another terminal:

```bash
cd frontend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the frontend directory:

```env
API_URL=http://127.0.0.1:8000
```

Start the Streamlit application:

```bash
streamlit run app.py
```

**Note:** The backend model files and required processed feature data must be available before running the application.

## Deployment

The application uses separate services:

- Streamlit for the interactive frontend.
- FastAPI deployed in vercel for the machine learning backend.

The frontend communicates with the deployed backend through an API URL configured using environment variables or Streamlit secrets.

## Project Objective

The objective of this project is to demonstrate how data analytics and unsupervised machine learning can be applied to transactional data to uncover customer purchasing patterns and generate insights that support data-driven business decisions.

## Author:
 # Aniude Paul Ifeanyi