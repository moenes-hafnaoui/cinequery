# This script handles loading the movie data, interacting with the local LLM, and processing user questions to find relevant movies.
import json
import pandas as pd
import ast
from llama_cpp import Llama

# --- Load and Prepare Movie Data ---
# Load the TMDB movie dataset from the CSV file.
print("Loading movie data from tmdb_5000_movies.csv...")
df = pd.read_csv("tmdb_5000_movies.csv", low_memory=False)

def parse_tmdb_genres(genre_str):
    """
    TMDB stores genres as a JSON string like:
    [{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]
    This function converts that string into a simple list of genre names.
    """
    try:
        # Use ast.literal_eval to safely parse the string as a Python literal
        genres_list = ast.literal_eval(genre_str)
        # Extract the 'name' from each genre dictionary
        return [g["name"] for g in genres_list if isinstance(g, dict) and "name" in g]
    except (ValueError, SyntaxError, TypeError):
        # If parsing fails, return an empty list
        return []

# Apply the parsing function to the 'genres' column to create a new 'genre_names' column
df["genre_names"] = df["genres"].apply(parse_tmdb_genres)

# Extract the release year from the 'release_date' column
df["release_year"] = pd.to_datetime(df["release_date"], errors='coerce').dt.year

print(f"Successfully loaded {len(df)} movies. Processed genres and years.")


# --- Load the Local LLM ---
# We use llama-cpp-python to run the Llama 2 model locally on CPU.
MODEL_PATH = "./llama-2-7b-chat.Q4_K_M.gguf"

try:
    print("Loading the local Llama 2 model...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,  # Maximum context length for the model
        n_threads=8, # Number of CPU threads to use for processing
        verbose=False # Set to True if you want detailed logs during generation
    )
    print("Local LLM loaded successfully.")
    llm_loaded = True
except Exception as e:
    print(f"Error loading LLM: {e}")
    print("The application will not work without the LLM model.")
    llm_loaded = False
    llm = None # Set llm to None so other functions know it's not available


# --- Core Functions for Processing Questions ---

def extract_parameters_from_question(question: str) -> dict:
    """
    This function takes a user's question and uses the local LLM to understand
    what the user is looking for (like genre, rating, year).
    It returns a dictionary containing the extracted parameters.
    If the LLM fails, it uses a simple method as a fallback.
    """
    if not llm_loaded or llm is None:
        # Fallback: Simple rule-based parsing if the LLM isn't available
        print("LLM not loaded, using rule-based fallback for parameter extraction.")
        params = {}
        question_lower = question.lower()

        # Define common genres to look for in the question
        genre_keywords = {
            'sci-fi': 'Science Fiction', 'science fiction': 'Science Fiction',
            'comedy': 'Comedy', 'action': 'Action', 'drama': 'Drama',
            'horror': 'Horror', 'romance': 'Romance', 'fantasy': 'Fantasy',
            'adventure': 'Adventure', 'thriller': 'Thriller'
        }

        # Check if any genre keyword is in the question
        for keyword, genre in genre_keywords.items():
            if keyword in question_lower:
                params["genre"] = genre
                break # Stop after finding the first match

        # Check for rating-related keywords
        if any(word in question_lower for word in ["top", "best", "high", "good", "rated"]):
            params["min_rating"] = 7.0 # Default minimum rating

        # Check for year-related keywords
        if "2010" in question_lower and "2020" in question_lower:
            params["year_range"] = [2010, 2020]
        elif "2000s" in question_lower:
            params["year_range"] = [2000, 2009]

        return params

    # If the LLM is loaded, use it to parse the question
    print(f"Using LLM to extract parameters from: '{question}'")
    # Format the prompt for the Llama 2 chat model
    prompt = f"""[INST] <<SYS>>
You are a precise movie query parser. Convert the user's question into a JSON object with these rules:
- "genre": string (e.g., "Science Fiction", "Comedy")
- "min_rating": float (0–10)
- "year_range": [start_year, end_year] as integers

Only include keys that are mentioned. Respond ONLY with valid JSON. No extra text.
<</SYS>>

Question: "{question}" [/INST]"""

    try:
        # Generate a response from the LLM
        response = llm(
            prompt,
            max_tokens=150, # Limit the response length
            temperature=0.1, # Lower temperature for more consistent output
            stop=["[INST]", "[/INST]", "</s>"], # Stop at these tokens
            echo=False # Don't include the prompt in the output
        )
        # Extract the text part of the response
        response_text = response['choices'][0]['text'].strip()
        print(f"LLM raw response: '{response_text}'")

        # Try to find the JSON part within the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
             json_str = response_text[start_idx:end_idx+1]
        else:
             json_str = response_text # Assume the whole thing is JSON if delimiters not found

        # Parse the JSON string into a Python dictionary
        params = json.loads(json_str)
        print(f"LLM extracted parameters: {params}")
        return params

    except Exception as e:
        print(f"Error with LLM processing: {e}. Falling back to rule-based.")
        # If LLM processing fails, use the rule-based method
        params = {}
        question_lower = question.lower()
        genre_keywords = {
            'sci-fi': 'Science Fiction', 'science fiction': 'Science Fiction',
            'comedy': 'Comedy', 'action': 'Action', 'drama': 'Drama',
            'horror': 'Horror', 'romance': 'Romance', 'fantasy': 'Fantasy',
            'adventure': 'Adventure', 'thriller': 'Thriller'
        }
        for keyword, genre in genre_keywords.items():
            if keyword in question_lower:
                params["genre"] = genre
                break
        if any(word in question_lower for word in ["top", "best", "high", "good", "rated"]):
            params["min_rating"] = 7.0
        if "2010" in question_lower and "2020" in question_lower:
            params["year_range"] = [2010, 2020]
        elif "2000s" in question_lower:
            params["year_range"] = [2000, 2009]
        return params


def find_movies_for_question(question: str, num_results: int = 3) -> str:
    """
    This function takes a user's question, extracts parameters,
    filters the movie data based on those parameters,
    sorts the results by rating, and returns a formatted string
    with the top movies found.
    """
    # Get the parameters from the question
    params = extract_parameters_from_question(question)
    print(f"Applying filters based on parameters: {params}")

    # Start with the full dataset
    filtered_movies = df.copy()

    # Apply filters based on the extracted parameters
    if "genre" in params:
        target_genre = params["genre"]
        # Filter movies where the target genre is in the list of genre names
        filtered_movies = filtered_movies[
            filtered_movies["genre_names"].apply(lambda genres: target_genre in genres)
        ]

    if "min_rating" in params:
        try:
            min_rating = float(params["min_rating"])
            # Filter movies with a vote average greater than or equal to the minimum
            filtered_movies = filtered_movies[filtered_movies["vote_average"] >= min_rating]
        except (ValueError, TypeError):
            print(f"Invalid minimum rating value: {params['min_rating']}")

    if "year_range" in params:
        try:
            start_year, end_year = map(int, params["year_range"])
            # Filter movies released within the specified year range
            # pd.notna ensures we only filter years that are actual numbers
            filtered_movies = filtered_movies[
                (pd.notna(filtered_movies["release_year"])) &
                (filtered_movies["release_year"] >= start_year) &
                (filtered_movies["release_year"] <= end_year)
            ]
        except (ValueError, TypeError, KeyError):
            print(f"Invalid year range value: {params['year_range']}")

    # Sort the remaining movies by vote_average (descending) and then release_year (descending)
    sorted_movies = filtered_movies.sort_values(["vote_average", "release_year"], ascending=[False, False])

    # Get the top 'num_results' movies
    top_movies = sorted_movies.head(num_results)

    if top_movies.empty:
        return "I couldn't find any movies matching your request."

    # Format the top movies into a readable string
    movie_list = []
    for _, row in top_movies.iterrows():
        title = row['title']
        year = int(row['release_year']) if pd.notna(row['release_year']) else 'N/A'
        rating = row['vote_average']
        movie_list.append(f"{title} ({year}) - Rating: {rating}/10")

    return f"Here are some great matches: {', '.join(movie_list)}"

# --- End of query_engine.py ---