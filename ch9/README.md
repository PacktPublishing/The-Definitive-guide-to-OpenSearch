# Chapter 9: Building Search Applications with OpenSearch

This chapter demonstrates how to build search applications using OpenSearch, including a complete Streamlit web application for movie search.

## Files

| File | Description |
|------|-------------|
| `search.py` | Basic OpenSearch query examples including match queries, fuzzy search, filters, and aggregations |
| `app.py` | Streamlit web application with autocomplete, search, and filtering capabilities |

## Prerequisites

- OpenSearch running locally on `localhost:9200`
- Python 3.x
- Required packages:
  ```bash
  pip install opensearch-py streamlit
  ```
- A `movies` index with fields: `title`, `genres`, `year`, `completions_title`, `sayt_title`

## Running the Examples

### Basic Search Examples

```bash
python search.py
```

This script demonstrates:
- Match queries (searching for "Star Wars")
- Bool queries with fuzzy matching and search-as-you-type
- Filter queries with term and range filters
- Aggregations for genre facets

### Streamlit Movie Search App

```bash
streamlit run app.py
```

This launches a web application featuring:
- **Autocomplete**: Get movie title suggestions as you type
- **Basic Search**: Search movies by title using match queries
- **Filtered Search**: Combine text search with genre and year filters

## Environment Variables

For `search.py`, you can optionally set:
- `OPENSEARCH_USERNAME` - OpenSearch username
- `OPENSEARCH_PASSWORD` - OpenSearch password

## Key Concepts Covered

- Connecting to OpenSearch using the Python client
- Completion suggesters for autocomplete functionality
- Match queries for full-text search
- Bool queries combining must and filter clauses
- Fuzzy matching for typo tolerance
- Range filters for numeric fields
- Term filters for keyword fields
- Aggregations for faceted navigation
