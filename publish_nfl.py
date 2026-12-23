import os
import re
import requests
import tweepy
from PIL import Image
from atproto import Client as BskyClient, models as bsky_models


def get_x_clients() -> tuple[tweepy.Client, tweepy.API]:
    api_key = os.environ["X_API_KEY"]
    api_secret = os.environ["X_API_SECRET"]
    access_token = os.environ["X_ACCESS_TOKEN"]
    access_secret = os.environ["X_ACCESS_TOKEN_SECRET"]

    client_v2 = tweepy.Client(
        consumer_key=api_key,
        consumer_secret=api_secret,
        access_token=access_token,
        access_token_secret=access_secret,
    )
    auth_v1 = tweepy.OAuth1UserHandler(api_key, api_secret, access_token, access_secret)
    api_v1 = tweepy.API(auth_v1)
    return client_v2, api_v1


def post_to_bluesky(post_text: str, chart_paths: list[str], alt_text: str) -> str:
    handle = os.environ["BLUESKY_HANDLE"]
    app_password = os.environ["BLUESKY_APP_PASSWORD"]

    client = BskyClient()
    client.login(handle, app_password)

    images_embed = []
    for path in chart_paths[:4]:
        if os.path.exists(path):
            with Image.open(path) as img:
                width, height = img.size
            with open(path, "rb") as f:
                img_bytes = f.read()
            upload = client.upload_blob(img_bytes)
            images_embed.append(
                bsky_models.AppBskyEmbedImages.Image(
                    alt=alt_text,
                    image=upload.blob,
                    aspect_ratio=bsky_models.AppBskyEmbedDefs.AspectRatio(
                        width=width,
                        height=height,
                    ),
                )
            )

    embed = bsky_models.AppBskyEmbedImages.Main(images=images_embed) if images_embed else None
    post_resp = client.send_post(text=post_text, embed=embed)
    rkey = post_resp.uri.split("/")[-1]
    clean_handle = handle.lstrip("@")
    return f"https://bsky.app/profile/{clean_handle}/post/{rkey}"


def post_to_facebook(post_text: str, chart_paths: list[str]) -> str:
    page_id = os.environ["FB_PAGE_ID"]
    token = os.environ["FB_PAGE_ACCESS_TOKEN"]

    existing_charts = [p for p in chart_paths if os.path.exists(p)]
    if existing_charts:
        url = f"https://graph.facebook.com/v27.0/{page_id}/photos"
        with open(existing_charts[0], "rb") as img:
            resp = requests.post(
                url,
                data={"caption": post_text, "access_token": token},
                files={"source": img},
                timeout=30,
            )
    else:
        url = f"https://graph.facebook.com/v27.0/{page_id}/feed"
        resp = requests.post(
            url,
            data={"message": post_text, "access_token": token},
            timeout=30,
        )

    resp.raise_for_status()
    data = resp.json()
    post_id = data.get("post_id") or data.get("id")
    if post_id and "_" in str(post_id):
        p_id, item_id = str(post_id).split("_", 1)
        return f"https://www.facebook.com/{p_id}/posts/{item_id}"
    return f"https://www.facebook.com/{page_id}"


def get_issue(repo: str, issue_number: str, token: str) -> dict:
    resp = requests.get(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def comment_and_close(repo: str, issue_number: str, token: str, message: str) -> None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    requests.post(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments",
        headers=headers,
        json={"body": message},
        timeout=30,
    ).raise_for_status()
    requests.patch(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}",
        headers=headers,
        json={"state": "closed"},
        timeout=30,
    ).raise_for_status()


def post_comment_only(repo: str, issue_number: str, token: str, message: str) -> None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    requests.post(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments",
        headers=headers,
        json={"body": message},
        timeout=30,
    ).raise_for_status()


def parse_issue(body: str) -> tuple[list[str], dict[str, str]]:
    chart_paths = re.findall(
        r"\!\[.*?\]\(https://raw\.githubusercontent\.com/[^/]+/[^/]+/[^/]+/(charts/[^)]+\.png)\)",
        body,
    )
    options: dict[str, str] = {}
    for num in ("1", "2", "3"):
        match = re.search(rf"\*\*{num}(?:\s*\([^)]+\))?:\*\*\s*(.+)", body)
        if match:
            options[num] = match.group(1).strip()
    return chart_paths, options


def main() -> None:
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]
    issue_number = os.environ["ISSUE_NUMBER"]
    comment_body = os.environ.get("COMMENT_BODY", "").strip()

    if not comment_body:
        return

    if comment_body.lower() in {"skip", "ignore", "close"}:
        comment_and_close(repo, issue_number, token, "Skipped. Closing NFL draft issue without posting.")
        return

    issue = get_issue(repo, issue_number, token)
    issue_title = issue.get("title", "NFL Analytics Chart")
    chart_paths, options = parse_issue(issue.get("body", ""))

    if comment_body in {"1", "2", "3"} and comment_body not in options:
        post_comment_only(
            repo,
            issue_number,
            token,
            f"Could not parse option `{comment_body}` from the issue body. Issue kept open.",
        )
        return

    post_text = options.get(comment_body, comment_body)

    if len(post_text) > 280:
        post_comment_only(
            repo,
            issue_number,
            token,
            f"Caption exceeds 280 characters ({len(post_text)} chars). Comment a shorter version or pick `1`, `2`, or `3`.",
        )
        return

    results = []
    errors = []

    # 1. Publish to X
    try:
        client_v2, api_v1 = get_x_clients()
        media_ids = []
        for path in chart_paths:
            if os.path.exists(path):
                media = api_v1.media_upload(filename=path)
                media_ids.append(media.media_id_string)
        response = client_v2.create_tweet(
            text=post_text,
            media_ids=media_ids if media_ids else None,
            user_auth=True,
        )
        x_url = f"https://x.com/pixelgaragedata/status/{response.data['id']}"
        results.append(f"- **X:** {x_url}")
    except Exception as e:
        errors.append(f"**X Error:** {e}")

    # 2. Publish to Bluesky
    #try:
     #   alt_text = f"{issue_title} by @pixelgaragedata"
      #  bsky_url = post_to_bluesky(post_text, chart_paths, alt_text)
       # results.append(f"- **Bluesky:** {bsky_url}")
    #except Exception as e:
        #errors.append(f"**Bluesky Error:** {e}")

    # 3. Publish to Facebook
    try:
        fb_url = post_to_facebook(post_text, chart_paths)
        results.append(f"- **Facebook:** {fb_url}")
    except Exception as e:
        errors.append(f"**Facebook Error:** {e}")

    if errors and not results:
        post_comment_only(
            repo,
            issue_number,
            token,
            "Failed to publish to X, Bluesky, and Facebook (issue kept open):\n\n" + "\n".join(errors),
        )
        raise RuntimeError("Publishing failed on all platforms.")

    if errors:
        post_comment_only(
            repo,
            issue_number,
            token,
            "Partially published (issue kept open due to an error on one or more platforms):\n\n"
            + "\n".join(results + errors)
            + f"\n\n> {post_text}",
        )
        raise RuntimeError("Partial publishing failure.")

    comment_and_close(
        repo,
        issue_number,
        token,
        "Published to X, Bluesky, and Facebook:\n" + "\n".join(results) + f"\n\n> {post_text}",
    )


if __name__ == "__main__":
    main()
