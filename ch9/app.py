import streamlit as st
from opensearchpy import OpenSearch

# Connect to OpenSearch
client = OpenSearch(hosts=[{"host": "localhost", "port": 9200}], use_ssl=False)

# Set page title
st.set_page_config(page_title="Movie Search App", layout="wide")
st.title(" Movie Search App with OpenSearch")

### Autocompletion
def get_autocomplete_suggestions(query):
    body = {
        "suggest": {
            "movie-suggest": {
                "prefix": query,
                "completion": {
                    "field": "completions_title",
                    "size": 5
                }
            }
        }
    }
    response = client.search(index="movies", body=body)
    return [
        option["text"]
        for option in response["suggest"][
            "movie-suggest"][0][
            "options"]]

# Streamlit UI for search input
search_query = st.text_input("Search for a movie:", "")

if search_query:
    suggestions = get_autocomplete_suggestions(search_query)
    if suggestions:
        st.write("Did you mean:")
        for s in suggestions:
            st.write(f"- {s}")






### Search
def search_movies(query):
    body = {
        "query": {
            "match": {
                "title": query
            }
        }
    }
    response = client.search(index="movies", body=body)
    return response["hits"]["hits"]


if st.button("Search"):
    results = search_movies(search_query)

    if results:
        for movie in results:
            source = movie["_source"]
            st.subheader(source["title"])
            st.write(f"Genre: {source['genres']}")
            st.write(f"Year: {source['year']}")
    else:
        st.warning("No results found")





### Filters
def get_genre_options():
    body = {
        "size": 0,
        "aggs": {
            "genres": {
                "terms": {
                    "field": "genres.keyword"
                }
            }
        }
    }

    response = client.search(index="movies", body=body)
    return [
        bucket["key"]
        for bucket in response["aggregations"]["genres"]["buckets"]
    ]


# UI for filters
genres = get_genre_options()
selected_genre = st.selectbox("Filter by Genre:", ["All"] + genres)
release_year = st.slider(
    "Filter by Release Year:",
    1900,
    2025,
    (2000, 2020)
)

### Search with Fileters
def search_movies_with_filters(query, genre, year_range):
    body = {
        "query": {
            "bool": {
                "must": [
                    {"match": {"title": query}}
                ],
                "filter": []
            }
        }
    }

    if genre != "All":
        body["query"]["bool"]["filter"].append(
            {"term": {"genres.keyword": genre}}
        )

    if year_range:
        body["query"]["bool"]["filter"].append(
            {
                "range": {
                    "year": {
                        "gte": year_range[0],
                        "lte": year_range[1]
                    }
                }
            }
        )

    response = client.search(index="movies", body=body)
    return response["hits"]["hits"]


if st.button("Search with Filters"):
    results = search_movies_with_filters(
        search_query,
        selected_genre,
        release_year
    )

    if results:
        for movie in results:
            source = movie["_source"]
            st.subheader(source["title"])
            st.write(f"Genre: {source['genres']}")
            st.write(f"Year: {source['year']}")
    else:
        st.warning("No results found")
