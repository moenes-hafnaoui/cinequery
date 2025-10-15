# CineQuery: Movie Assistant with Local LLM

This project demonstrates a natural language movie search assistant powered by a local Large Language Model (LLM). It allows users to ask questions about movies (e.g., "Top-rated sci-fi movies from 2010-2020") and receive relevant results along with data visualizations.

## Features

*   **Natural Language Queries:** Ask about movies using plain English.
*   **Local LLM Integration:** Uses [Llama 2 7B Chat (GGUF)](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF) via `llama-cpp-python` for query understanding (no external API calls for inference).
*   **Data Filtering:** Filters a movie dataset based on genre, rating, and release year extracted from the query.
*   **Interactive UI:** Built with [Streamlit](https://streamlit.io/).
*   **Data Visualizations:** Provides charts (histogram, bar chart, line chart) showing insights into the results.

## Dataset

This project uses the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). The dataset includes information like title, release date, genres, vote average, and overview for approximately 5000 movies.

*   **Note:** The dataset's release dates cap around 2017. Queries for movies released significantly after this may yield no results.

## Model

The local LLM used is [Llama-2-7b-Chat-GGUF](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF) (specifically the `Q4_K_M` quantized version). This model runs on your CPU using `llama-cpp-python`.

## Setup

1.  **Prerequisites:**
    *   Python 3.10 or higher
    *   A suitable command line interface (e.g., Git Bash, Terminal, Command Prompt)
    *   Access to a Python package manager (pip, usually comes with Python)

2.  **Clone/Download:** Get the code to your local machine.
3.  **Create a Virtual Environment (Recommended):**
    ```bash
    cd C:\cinequery
    python -m venv venv
    ```
4.  **Activate the Virtual Environment:**
    *   On Windows (Git Bash/Command Prompt):
        ```bash
        source venv/Scripts/activate
        # or
        venv\Scripts\activate.bat
        ```
    *   On macOS/Linux:
        ```bash
        source venv/bin/activate
        ```
5.  **Install Dependencies:**
    ```bash
    pip install streamlit pandas matplotlib plotly llama-cpp-python
    ```
6.  **Download the Model:** You need the `llama-2-7b-chat.Q4_K_M.gguf` model file. You can download it using `huggingface-cli` (install it via `pip install huggingface_hub`) or manually from the [Hugging Face model page](https://huggingface.co/TheBloke/Llama-2-7b-Chat-GGUF). Place the downloaded `.gguf` file inside your `cinequery` project folder.
7.  **Place Dataset:** Ensure the `tmdb_5000_movies.csv` file is inside your `cinequery` project folder.
8.  **Run the Application:**
    ```bash
    streamlit run app.py
    ```
    Your browser should open the application at `http://localhost:8501`.

## Usage

1.  Enter your movie question in the text input box (e.g., "Top-rated sci-fi movies from 2010 to 2020").
2.  Click the "Find Movies" button.
3.  View the LLM's response and the table/chart results in the web interface.

## Project Structure

*   `app.py`: The Streamlit application code.
*   `query_engine.py`: Core logic for loading data, interacting with the LLM, and processing queries.
*   `tmdb_5000_movies.csv`: The movie dataset.
*   `llama-2-7b-chat.Q4_K_M.gguf`: The local LLM model file (needs to be downloaded separately).
*   `README.md`: This file.

## Author

[Moenes Hafnaoui] 
