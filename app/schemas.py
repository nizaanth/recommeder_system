from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MovieRecommendation(BaseModel):
    """Schema for a single movie recommendation."""
    
    title: str = Field(..., description="Movie title")
    movie_id: int = Field(..., description="TMDB movie ID")
    similarity_score: float = Field(..., description="Cosine similarity score (0-1)")
    tags_preview: Optional[str] = Field(None, description="Preview of the movie tags")


class RecommendRequest(BaseModel):
    """Schema for movie recommendation request."""
    
    movie_title: str = Field(..., description="Title of the movie to get recommendations for")
    top_n: int = Field(5, ge=1, le=20, description="Number of recommendations to return (1-20)")


class RecommendResponse(BaseModel):
    """Response with movie recommendations."""
    
    original_movie: str = Field(..., description="Original movie title that recommendations are based on")
    recommendations: List[MovieRecommendation] = Field(..., description="List of recommended movies")


class RandomMoviesRequest(BaseModel):
    """Schema for random movies request."""
    
    count: int = Field(10, ge=1, le=50, description="Number of random movies to return (1-50)")


class RandomMovie(BaseModel):
    """Schema for a random movie."""
    
    title: str = Field(..., description="Movie title")
    movie_id: int = Field(..., description="TMDB movie ID")
    tags_preview: Optional[str] = Field(None, description="Preview of the movie tags")


class RandomMoviesResponse(BaseModel):
    """Response with random movies."""
    
    movies: List[RandomMovie] = Field(..., description="List of random movies")


class TrainResponse(BaseModel):
    """Response after training/retraining the model."""
    
    message: str = Field(..., description="Status message")
    movie_count: int = Field(..., description="Number of movies in the dataset")
    vocabulary_size: int = Field(..., description="Size of the vocabulary used for vectorization")


class ModelInfoResponse(BaseModel):
    """Information about the loaded model."""
    
    is_loaded: bool = Field(..., description="Whether the model is currently loaded")
    movie_count: Optional[int] = Field(None, description="Number of movies in the dataset if loaded")
    vocabulary_size: Optional[int] = Field(None, description="Size of the vocabulary if loaded")
    available_movies_count: Optional[int] = Field(None, description="Total number of available movies")


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error message")
    details: Optional[str] = Field(None, description="Additional error details")

