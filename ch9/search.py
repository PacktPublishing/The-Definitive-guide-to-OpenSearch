import json

from opensearchpy import OpenSearch
import os

username = os.getenv('OPENSEARCH_USERNAME')
password = os.getenv('OPENSEARCH_PASSWORD')

# Define OpenSearch connection details 
host = "localhost"  # Change if using a different host
port = 9200
auth = (username, password)  # Replace with actual credentials if required

# Connect to OpenSearch 
# In this example, we're using an access pattern with use_ssl=False, which is acceptable for development.
# However, for production environments, it's a best practice to enable SSL for secure communication.
client = OpenSearch(hosts=[{"host": host, "port": port}], http_auth=None, use_ssl=False, )


def pretty_print(response):
    print(json.dumps(response, separators=(",", ":")))


# Define a search query
pretty_print(client.cluster.health())

query = {
    "query": {
        "match": {
            "title": "Star Wars"
        }
    }
}
response = client.search(index="movies", body=query)
pretty_print(response['hits']['hits'])

query = {
    "query": {
        "bool": {
            "should": [
                {
                    "match_phrase_prefix": {
                        "sayt_title": "Inc"
                    }
                },
                {
                    "match": {
                        "title": {
                            "query": "Inseption",
                            "fuzziness": "auto"
                        }
                    }
                }
            ]
        }
    }
}

response = client.search(index="movies", body=query)
pretty_print(response['hits']['hits'])

query = {
    "query": {
        "bool": {
            "filter": [
                {
                    "term": {
                        "genres.keyword": "Sci-Fi"
                    }
                },
                {
                    "range": {
                        "year": {
                            "gte": 1900,
                            "lte": 2030
                        }
                    }
                }
            ]
        }
    }
}

response = client.search(index="movies", body=query)
pretty_print(response['hits']['hits'])

query = {
    "size": 0,
    "aggs": {
        "genres": {
            "terms": {
                "field": "genres.keyword",
                "size": 10
            }
        }
    }
}

response = client.search(index="movies", body=query)
for bucket in response["aggregations"]["genres"]["buckets"]:
    print(f"{bucket['key']}: {bucket['doc_count']} movies")