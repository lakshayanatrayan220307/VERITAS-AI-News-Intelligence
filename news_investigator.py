
import requests


NEWS_API_URL = "https://newsapi.org/v2/everything"


def search_news(query, api_key, page_size=5):
    """
    Search for news articles related to the given claim.
    """

    if not query or not query.strip():
        return {
            "success": False,
            "articles": [],
            "error": "Please provide a news topic to investigate."
        }

    if not api_key:
        return {
            "success": False,
            "articles": [],
            "error": "NewsAPI key is missing. Check your Streamlit secrets."
        }

    params = {
        "q": query.strip(),
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": page_size,
        "apiKey": api_key
    }

    try:
        response = requests.get(
            NEWS_API_URL,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            return {
                "success": False,
                "articles": [],
                "error": data.get("message", "NewsAPI returned an error.")
            }

        articles = []

        for article in data.get("articles", []):
            articles.append({
                "title": article.get("title"),
                "description": article.get("description"),
                "source": article.get("source", {}).get("name"),
                "published_at": article.get("publishedAt"),
                "url": article.get("url")
            })

        return {
            "success": True,
            "articles": articles,
            "error": None
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "articles": [],
            "error": "News search timed out. Please try again."
        }

    except requests.exceptions.RequestException:
        return {
            "success": False,
            "articles": [],
            "error": "Could not connect to NewsAPI. Check your internet connection or API configuration."
        }

    except ValueError:
        return {
            "success": False,
            "articles": [],
            "error": "NewsAPI returned an invalid response."
        }
