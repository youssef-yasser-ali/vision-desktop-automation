import logging
import requests
import time
import urllib3
from typing import List, Dict
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import API_URL as CONFIG_API_URL

# Suppress SSL warnings for fallback case
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)


class BlogPostClient:
    """Fetch blog posts from JSONPlaceholder API."""
    
    API_URL = CONFIG_API_URL
    
    @staticmethod
    def _create_session() -> requests.Session:
        """Create a requests session with optimized settings."""
        session = requests.Session()
        
        # Only retry on HTTP errors, not connection errors (to avoid rapid retries)
        retry_strategy = Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            # Don't retry on connection errors - we handle those manually
            connect=0,
            read=0,
            redirect=0
        )
        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=1,
            pool_maxsize=1
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session
    
    @staticmethod
    def fetch_posts(limit: int = 10, max_retries: int = 3) -> List[Dict]:
        """
        Fetch blog posts from API with retry logic.
        
        Args:
            limit: Number of posts to fetch
            max_retries: Maximum number of retry attempts
            
        Returns:
            List of post dictionaries
        """
        # Use browser-like headers to avoid being blocked
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Cache-Control': 'no-cache'
        }
        
        # Create a fresh session for each attempt to avoid connection reuse issues
        for attempt in range(max_retries):
            session = None
            try:
                if attempt > 0:
                    wait_time = 3 * attempt  # Linear backoff: 3s, 6s
                    logger.info(f"⏳ Waiting {wait_time} seconds before retry (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    logger.info(f"🌐 Fetching {limit} posts from API...")
                
                # Create fresh session for each attempt
                session = BlogPostClient._create_session()
                
                response = session.get(
                    BlogPostClient.API_URL,
                    timeout=(10, 30),  # (connect timeout, read timeout)
                    headers=headers,
                    verify=True,  # SSL verification
                    allow_redirects=True
                )
                response.raise_for_status()
                
                posts = response.json()[:limit]
                logger.info(f"✓ Successfully fetched {len(posts)} posts")
                return posts
                
            except requests.exceptions.SSLError as e:
                logger.warning(f"⚠️  SSL error: {e}")
                if attempt < max_retries - 1:
                    logger.info("   Trying again with relaxed SSL settings...")
                    # Try with verify=False as fallback (less secure but might work)
                    try:
                        if session is None:
                            session = BlogPostClient._create_session()
                        response = session.get(
                            BlogPostClient.API_URL,
                            timeout=(10, 30),
                            headers=headers,
                            verify=False,
                            allow_redirects=True
                        )
                        response.raise_for_status()
                        posts = response.json()[:limit]
                        logger.info(f"✓ Successfully fetched {len(posts)} posts (with relaxed SSL)")
                        return posts
                    except Exception as e2:
                        if attempt == max_retries - 1:
                            logger.error(f"✗ SSL verification failed: {e2}")
                
            except requests.exceptions.ConnectionError as e:
                error_msg = str(e)
                if attempt < max_retries - 1:
                    logger.warning(f"⚠️  Connection error (attempt {attempt + 1}/{max_retries}): Connection reset")
                else:
                    logger.error(f"✗ Failed to fetch posts after {max_retries} attempts")
                    logger.error(f"   Error: Connection reset by peer")
                    logger.error("   💡 This might be due to:")
                    logger.error("      - Network/firewall blocking the connection")
                    logger.error("      - Server rate limiting")
                    logger.error("      - SSL/TLS negotiation issues")
                    logger.error("   💡 Try opening https://jsonplaceholder.typicode.com/posts in your browser")
                    return []
                    
            except requests.exceptions.Timeout as e:
                if attempt < max_retries - 1:
                    logger.warning(f"⚠️  Request timeout: {e}")
                else:
                    logger.error(f"✗ Request timed out after {max_retries} attempts")
                    logger.error("   💡 The API may be slow or unavailable")
                    return []
                    
            except requests.exceptions.HTTPError as e:
                logger.error(f"✗ HTTP error {e.response.status_code}: {e}")
                return []
                
            except requests.RequestException as e:
                if attempt < max_retries - 1:
                    logger.warning(f"⚠️  Request failed: {e}")
                else:
                    logger.error(f"✗ Failed to fetch posts: {e}")
                    logger.error("   💡 Please check your network connection and try again")
                    return []
            finally:
                if session:
                    session.close()
        
        return []
    
    @staticmethod
    def format_post(post: Dict) -> str:
        """
        Format post for Notepad.
        
        Args:
            post: Post dictionary with 'title' and 'body'
            
        Returns:
            Formatted string
        """
        return f"Title: {post['title']}\n\n{post['body']}"


def setup_logging(level=logging.INFO):
    """
    Configure logging for the application.
    
    Args:
        level: Logging level (default: INFO)
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

