from .tools import (
    DesearchTool,
    BasicWebSearchTool,
    BasicTwitterSearchTool,
    AIWebLinksSearchTool,
    AIXLinksSearchTool,
    SearchApiTool,
    WebExtractTool,
    FetchTweetsByUrlsTool,
    FetchTweetsByIdTool,
    FetchLatestTweetsTool,
    FetchTweetsAndRepliesByUserTool,
    FetchRepliesByPostTool,
    FetchRetweetsByPostTool,
    FetchTwitterUserTool,
    SearchTweetsByUserTool,
    FetchTwitterTrendsTool,
    TikTokTool,
    FacebookTool,
    InstagramTool,
    YouTubeTool,
    RedditTool,
    ThreadsTool,
    PeopleSearchTool,
    PeopleProfilesTool,
    CompanySearchTool,
    CompanyEnrichTool,
    CompanyTasksTool,
    CompanyTaskControlTool,
)

# Default tools for create_search_agent.
search_tools = [
    SearchApiTool(),
    BasicWebSearchTool(),
    BasicTwitterSearchTool(),
    WebExtractTool(),
]

# AI Search is opt-in for existing customers.
legacy_search_tools = [
    DesearchTool(),
    AIWebLinksSearchTool(),
    AIXLinksSearchTool(),
]

# Group Twitter-related tools into a separate list
twitter_tools = [
    BasicTwitterSearchTool(),
    FetchTweetsByUrlsTool(),
    FetchTweetsByIdTool(),
    FetchLatestTweetsTool(),
    FetchTweetsAndRepliesByUserTool(),
    FetchRepliesByPostTool(),
    FetchRetweetsByPostTool(),
    FetchTwitterUserTool(),
    SearchTweetsByUserTool(),
    FetchTwitterTrendsTool(),
]

# One tool per platform; each takes an `action` (search, post, profile,
# profile_posts, comments, hashtag, and trending on TikTok; YouTube, Reddit and
# Threads have their own actions, such as transcript or subreddit_posts).
social_tools = [
    TikTokTool(),
    FacebookTool(),
    InstagramTool(),
    YouTubeTool(),
    RedditTool(),
    ThreadsTool(),
]

# Group People Search tools into a separate list. people_search_tool is billed
# and takes minutes, so it is not part of search_tools.
people_tools = [
    PeopleSearchTool(),
    PeopleProfilesTool(),
]

# Group People Search tools into a separate list. people_search_tool is billed
# and takes minutes, so it is not part of search_tools.
people_tools = [
    PeopleSearchTool(),
    PeopleProfilesTool(),
]

# Group Company Search tools into a separate list. company_search_tool and
# company_enrich_tool are billed and take minutes, so they are not part of
# search_tools.
company_tools = [
    CompanySearchTool(),
    CompanyEnrichTool(),
    CompanyTasksTool(),
    CompanyTaskControlTool(),
]
