from __future__ import annotations

import logging
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import PorterStemmer

LOGGER = logging.getLogger(__name__)

MODEL_DIR = Path("app_data")
MODEL_PATH = MODEL_DIR / "movie_recommender.joblib"
DATA_DIR = Path("data")

@dataclass
class TrainedModel:
    vectorizer: CountVectorizer
    similarity_matrix: np.ndarray
    movies_df: pd.DataFrame
    feature_names: List[str]

    def find_similar_movies(self, movie_title: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Find similar movies based on cosine similarity"""
        try:
            # Try exact match first
            exact_matches = self.movies_df[self.movies_df['title'] == movie_title]
            if len(exact_matches) == 0:
                # Try case-insensitive match
                matches = self.movies_df[self.movies_df['title'].str.lower() == movie_title.lower()]
                if len(matches) == 0:
                    # Try partial match
                    matches = self.movies_df[self.movies_df['title'].str.contains(movie_title, case=False)]
                    if len(matches) == 0:
                        raise ValueError(f"Movie '{movie_title}' not found in dataset")
                    elif len(matches) > 1:
                        # If multiple partial matches, suggest alternatives
                        suggestions = matches['title'].tolist()[:5]
                        raise ValueError(f"Movie '{movie_title}' not found. Did you mean: {', '.join(suggestions)}?")
                    else:
                        index = matches.index[0]
                else:
                    index = matches.index[0]
            else:
                index = exact_matches.index[0]
                
            distances = list(enumerate(self.similarity_matrix[index]))
            distances = sorted(distances, reverse=True, key=lambda x: x[1])
            
            recommendations = []
            for i in distances[1:top_n+1]:  # Skip the first one (itself)
                movie_idx = i[0]
                movie_data = self.movies_df.iloc[movie_idx]
                recommendations.append({
                    'title': movie_data['title'],
                    'movie_id': int(movie_data['movie_id']),
                    'similarity_score': float(i[1]),
                    'tags_preview': movie_data['tags'][:100] + "..." if len(movie_data['tags']) > 100 else movie_data['tags']
                })
            
            return recommendations
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"Error finding similar movies: {str(e)}")


class MovieRecommenderService:
    def __init__(self) -> None:
        self._model: Optional[TrainedModel] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def movie_titles(self) -> List[str]:
        if not self._model:
            return []
        return self._model.movies_df['title'].tolist()

    def _clean_data(self, movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the TMDB data"""
        LOGGER.info("Columns in movies_df: %s", movies_df.columns.tolist())
        LOGGER.info("Columns in credits_df: %s", credits_df.columns.tolist())
        
        # Check and rename columns to handle different naming conventions
        movies_columns_map = {}
        credits_columns_map = {}
        
        # Map expected columns to actual columns (case-insensitive)
        expected_movies_cols = {'id', 'title', 'overview', 'genres', 'keywords'}
        expected_credits_cols = {'movie_id', 'cast', 'crew'}
        
        for col in movies_df.columns:
            lower_col = col.lower()
            if lower_col in expected_movies_cols:
                movies_columns_map[col] = lower_col
        
        for col in credits_df.columns:
            lower_col = col.lower()
            if lower_col in expected_credits_cols:
                credits_columns_map[col] = lower_col
        
        # Rename columns
        movies_df = movies_df.rename(columns=movies_columns_map)
        credits_df = credits_df.rename(columns=credits_columns_map)
        
        # Keep only the columns we need
        movies_cols_to_keep = [col for col in ['id', 'title', 'overview', 'genres', 'keywords'] 
                              if col in movies_df.columns]
        credits_cols_to_keep = [col for col in ['movie_id', 'cast', 'crew'] 
                               if col in credits_df.columns]
        
        movies_df = movies_df[movies_cols_to_keep].copy()
        credits_df = credits_df[credits_cols_to_keep].copy()
        
        # Merge datasets
        merged_df = movies_df.merge(credits_df, left_on='id', right_on='movie_id', how='inner')
        
        # Drop rows with missing values in critical columns
        critical_cols = ['title', 'overview', 'genres']
        merged_df = merged_df.dropna(subset=critical_cols)
        
        # Fill missing values in other columns
        for col in ['keywords', 'cast', 'crew']:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].fillna('[]')
        
        # Convert string representations to lists
        def convert_to_name_list(text):
            if pd.isna(text) or text == '[]':
                return []
            try:
                if isinstance(text, str):
                    return [item['name'] for item in ast.literal_eval(text)]
                return []
            except (ValueError, SyntaxError, TypeError):
                return []
        
        for col in ['genres', 'keywords']:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].apply(convert_to_name_list)
        
        # Convert cast - keep top 3
        def convert_cast(text):
            if pd.isna(text) or text == '[]':
                return []
            try:
                if isinstance(text, str):
                    cast_data = ast.literal_eval(text)
                    cast_list = []
                    for i, item in enumerate(cast_data):
                        if i < 3 and 'name' in item:
                            cast_list.append(item['name'])
                    return cast_list
                return []
            except (ValueError, SyntaxError, TypeError):
                return []
        
        if 'cast' in merged_df.columns:
            merged_df['cast'] = merged_df['cast'].apply(convert_cast)
        
        # Fetch director from crew
        def fetch_director(text):
            if pd.isna(text) or text == '[]':
                return []
            try:
                if isinstance(text, str):
                    crew_data = ast.literal_eval(text)
                    for item in crew_data:
                        if 'job' in item and item['job'] == 'Director' and 'name' in item:
                            return [item['name']]
                return []
            except (ValueError, SyntaxError, TypeError):
                return []
        
        if 'crew' in merged_df.columns:
            merged_df['crew'] = merged_df['crew'].apply(fetch_director)
        
        # Convert overview to list of words
        merged_df['overview'] = merged_df['overview'].apply(
            lambda x: x.split() if isinstance(x, str) else []
        )
        
        # Remove spaces from all text fields
        def remove_space(items):
            if not items:
                return []
            return [str(item).replace(" ", "") for item in items]
        
        for column in ['cast', 'crew', 'genres', 'keywords']:
            if column in merged_df.columns:
                merged_df[column] = merged_df[column].apply(remove_space)
        
        # Combine all tags
        tags_components = ['overview']
        for col in ['genres', 'keywords', 'cast', 'crew']:
            if col in merged_df.columns:
                tags_components.append(col)
        
        merged_df['tags'] = merged_df[tags_components].apply(
            lambda row: sum([row[col] for col in tags_components], []), axis=1
        )
        
        # Create final dataframe
        final_df = merged_df[['id', 'title', 'tags']].copy()
        final_df.rename(columns={'id': 'movie_id'}, inplace=True)
        
        # Convert tags list to string
        final_df['tags'] = final_df['tags'].apply(
            lambda x: " ".join(x) if x else ""
        )
        
        # Convert to lowercase
        final_df['tags'] = final_df['tags'].apply(
            lambda x: x.lower() if isinstance(x, str) else ""
        )
        
        # Apply stemming
        ps = PorterStemmer()
        def stem_text(text):
            if not text or not isinstance(text, str):
                return ""
            words = text.split()
            stemmed_words = []
            for word in words:
                try:
                    stemmed_words.append(ps.stem(word))
                except:
                    stemmed_words.append(word)
            return " ".join(stemmed_words)
        
        final_df['tags'] = final_df['tags'].apply(stem_text)
        
        # Remove duplicates and empty tags
        final_df = final_df[final_df['tags'].str.len() > 0]
        final_df = final_df.drop_duplicates(subset=['movie_id'])
        
        LOGGER.info("Final dataset shape: %s", final_df.shape)
        return final_df

    def load_or_train(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        
        if MODEL_PATH.exists():
            LOGGER.info("Loading model from %s", MODEL_PATH)
            try:
                bundle = joblib.load(MODEL_PATH)
                self._model = TrainedModel(
                    vectorizer=bundle["vectorizer"],
                    similarity_matrix=bundle["similarity_matrix"],
                    movies_df=bundle["movies_df"],
                    feature_names=bundle["feature_names"]
                )
                LOGGER.info("Model loaded successfully with %d movies", len(self._model.movies_df))
                return
            except Exception as e:
                LOGGER.error("Failed to load model: %s", str(e))
                # Fall through to training

        LOGGER.info("Training new movie recommendation model on TMDB dataset")
        
        try:
            # Load data
            movies_path = DATA_DIR / "tmdb_5000_movies.csv"
            credits_path = DATA_DIR / "tmdb_5000_credits.csv"
            
            if not movies_path.exists() or not credits_path.exists():
                raise FileNotFoundError("TMDB data files not found. Please ensure data/tmdb_5000_movies.csv and data/tmdb_5000_credits.csv exist")
            
            # Load with error handling for different encodings
            try:
                movies_df = pd.read_csv(movies_path)
            except UnicodeDecodeError:
                movies_df = pd.read_csv(movies_path, encoding='latin-1')
            
            try:
                credits_df = pd.read_csv(credits_path)
            except UnicodeDecodeError:
                credits_df = pd.read_csv(credits_path, encoding='latin-1')
            
            # Clean and preprocess data
            cleaned_df = self._clean_data(movies_df, credits_df)
            
            if len(cleaned_df) == 0:
                raise ValueError("No valid data after cleaning")
            
            # Create vectorizer and similarity matrix
            vectorizer = CountVectorizer(max_features=5000, stop_words='english')
            vectors = vectorizer.fit_transform(cleaned_df['tags']).toarray()
            similarity_matrix = cosine_similarity(vectors)
            
            # Create model bundle
            self._model = TrainedModel(
                vectorizer=vectorizer,
                similarity_matrix=similarity_matrix,
                movies_df=cleaned_df,
                feature_names=vectorizer.get_feature_names_out().tolist()
            )
            
            # Save model
            joblib.dump({
                "vectorizer": vectorizer,
                "similarity_matrix": similarity_matrix,
                "movies_df": cleaned_df,
                "feature_names": vectorizer.get_feature_names_out().tolist()
            }, MODEL_PATH)
            
            LOGGER.info("Model trained and saved successfully with %d movies", len(cleaned_df))
            LOGGER.info("Vocabulary size: %d", len(vectorizer.get_feature_names_out()))
            
        except Exception as e:
            LOGGER.error("Error training model: %s", str(e))
            raise

    def recommend_movies(self, movie_title: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Get movie recommendations for a given movie title"""
        if not self._model:
            raise RuntimeError("Model not loaded")
        
        return self._model.find_similar_movies(movie_title, top_n)

    def get_random_movies(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get random movies from the dataset"""
        if not self._model:
            raise RuntimeError("Model not loaded")
        
        random_movies = self._model.movies_df.sample(min(n, len(self._model.movies_df)))
        return [
            {
                'title': row['title'],
                'movie_id': int(row['movie_id']),
                'tags_preview': row['tags'][:100] + "..." if len(row['tags']) > 100 else row['tags']
            }
            for _, row in random_movies.iterrows()
        ]

    def retrain(self) -> None:
        """Retrain the model from scratch"""
        LOGGER.info("Retraining model from scratch")
        MODEL_PATH.unlink(missing_ok=True)
        self._model = None
        self.load_or_train()


# Singleton service
movie_recommender_service = MovieRecommenderService()

