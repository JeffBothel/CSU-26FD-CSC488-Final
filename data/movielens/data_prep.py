import pandas as pd

# Load the MovieLens dataset
scores = pd.read_csv('data/movielens/genome_scores.csv')
tags = pd.read_csv('data/movielens/genome_tags.csv')
links = pd.read_csv('data/movielens/link.csv')
movies = pd.read_csv('data/movielens/movie.csv')
ratings = pd.read_csv('data/movielens/rating.csv')
tags = pd.read_csv('data/movielens/tag.csv')

# Joining the rating and movie data into one dataset
dataset = ratings.merge(movies, on='movieId', how='left', validate='m:1')

# Save the merged dataset to a JSON file for use in training.
dataset.to_json('data/training/movielense.jsonl', orient='records', lines=True)
