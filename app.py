# This script creates the Streamlit web interface for the movie query application.
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
# Import the functions we defined in query_engine.py
from query_engine import find_movies_for_question, df # Also import df for visualizations

# --- Configure the Streamlit Page ---
# Set the title, icon, and layout for the web page
st.set_page_config(
    page_title="CineQuery",
    page_icon="🎬",
    layout="wide", # Use a wide layout for better space utilization
)

# --- Display Header ---
st.title("🎬 CineQuery: Ask About Movies in Plain English")
st.markdown("""
This demo uses a local LLM to understand your natural language questions about movies and find relevant results from a database.
""")

# --- Input Section ---
st.header("What are you looking for?")
user_input = st.text_input("Enter your movie question (e.g., 'Top-rated sci-fi movies from 2010-2020', 'Comedies with high ratings')", "")

# --- Process the Question when Button is Clicked ---
if st.button("Find Movies"):
    if user_input:
        # Show a spinner while processing
        with st.spinner("Analyzing your question with the local LLM..."):
            try:
                # Call the function from query_engine.py to get the answer
                answer = find_movies_for_question(user_input)
            except Exception as e:
                st.error(f"An error occurred while processing your query: {e}")
                st.stop() # Stop execution if there's an error

        # Display the answer from the query engine
        st.subheader("LLM Response:")
        st.success(answer) # Use a success message box for the answer

        # --- Show Data Table and Visualizations ---
        # This part re-runs the filtering logic to get the data for the table/chart.
        from query_engine import extract_parameters_from_question, parse_tmdb_genres

        params = extract_parameters_from_question(user_input)
        filtered_df = df.copy()
        filtered_df["genre_names"] = filtered_df["genres"].apply(parse_tmdb_genres)
        filtered_df["release_year"] = pd.to_datetime(filtered_df["release_date"], errors='coerce').dt.year

        if "genre" in params:
            target_genre = params["genre"]
            filtered_df = filtered_df[
                filtered_df["genre_names"].apply(lambda genres: target_genre in genres)
            ]

        if "min_rating" in params:
            try:
                min_rating = float(params["min_rating"])
                filtered_df = filtered_df[filtered_df["vote_average"] >= min_rating]
            except (ValueError, TypeError):
                pass

        if "year_range" in params:
            try:
                start_year, end_year = map(int, params["year_range"])
                filtered_df = filtered_df[
                    (pd.notna(filtered_df["release_year"])) &
                    (filtered_df["release_year"] >= start_year) &
                    (filtered_df["release_year"] <= end_year)
                ]
            except (ValueError, TypeError, KeyError):
                pass

        # Sort the results
        filtered_df = filtered_df.sort_values(["vote_average", "release_year"], ascending=[False, False])
        top_results = filtered_df.head(10) # Get top 10 for the table/chart

        if not top_results.empty:
            # Display a table of the results
            st.subheader("Top Matching Movies (Table):")
            display_columns = ['title', 'release_year', 'vote_average', 'genre_names']
            st.dataframe(top_results[display_columns].reset_index(drop=True), use_container_width=True)

            # --- Create Visualizations ---
            st.subheader("Data Insights")

            # 1. Rating Distribution Histogram
            if 'vote_average' in top_results.columns and not top_results['vote_average'].dropna().empty:
                 fig, ax = plt.subplots()
                 ax.hist(top_results['vote_average'].dropna(), bins=10, edgecolor='black', alpha=0.7)
                 ax.set_xlabel('Rating (vote_average)')
                 ax.set_ylabel('Number of Movies')
                 ax.set_title('Distribution of Movie Ratings in Results')
                 st.pyplot(fig)
                 plt.close(fig) # Close the figure to free memory

            # 2. Top Genres Bar Chart (using Plotly)
            if 'genre_names' in top_results.columns:
                genres_exploded = top_results.explode('genre_names')
                genre_counts = genres_exploded['genre_names'].value_counts().head(10)
                if not genre_counts.empty:
                    fig_genres = px.bar(
                        x=genre_counts.values,
                        y=genre_counts.index,
                        orientation='h',
                        labels={'x': 'Count', 'y': 'Genre'},
                        title='Top Genres in Results'
                    )
                    fig_genres.update_layout(yaxis={'categoryorder':'total ascending'})
                    st.plotly_chart(fig_genres, use_container_width=True)

            # 3. Release Year Trend Line Chart (using Plotly)
            if 'release_year' in top_results.columns and not top_results['release_year'].dropna().empty:
                 year_counts = top_results['release_year'].value_counts().sort_index()
                 if not year_counts.empty:
                     fig_year = px.line(
                         x=year_counts.index,
                         y=year_counts.values,
                         title='Number of Results per Release Year',
                         labels={'x': 'Release Year', 'y': 'Number of Movies'}
                     )
                     st.plotly_chart(fig_year, use_container_width=True)

        else:
            st.warning("No movies found matching your criteria based on the filters.")

    else:
        st.warning("Please enter a movie question.")

# --- Footer ---
st.markdown("---")
st.caption("Powered by a local LLM (Llama-2-7B-Chat-GGUF) and Streamlit.")