#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import requests
from typing import List, Dict
from config.app_config import REPO_OWNER, REPO_NAME, ACCESS_TOKEN, GITEE_API_BASE, REQUEST_TIMEOUT, DEFAULT_PER_PAGE

def fetch_pull_requests(access_token: str = ACCESS_TOKEN, state: str = "all", 
                       per_page: int = 100, max_pages: int = None) -> List[Dict]:
    """获取PR列表"""
    url = f"{GITEE_API_BASE}/repos/{REPO_OWNER}/{REPO_NAME}/pulls"
    headers = {
        "Authorization": f"token {access_token}",
        "Accept": "application/json"
    }
    params = {
        "state": state,
        "per_page": per_page
    }
    all_pull_requests = []
    page = 1
    
    while True:
        params["page"] = page
        try:
            response = requests.get(url, headers=headers, params=params, timeout=REQUEST_TIMEOUT)
            if response.status_code != 200:
                print(f"请求失败，状态码: {response.status_code}")
                break
            pull_requests = response.json()
            if not pull_requests:
                break
            all_pull_requests.extend(pull_requests)
            if len(all_pull_requests) % 100 == 0:
                print(f"已获取 {len(all_pull_requests)} 个PR...")
            if max_pages is not None and page >= max_pages:
                break
            page += 1
        except Exception as e:
            print(f"请求异常: {e}")
            break
    
    return all_pull_requests

def extract_pr_info(pr: Dict) -> Dict:
    """提取PR关键信息"""
    return {
        "number": pr["number"],
        "title": pr["title"],
        "created_at": pr["created_at"],
        "merge_status": pr.get("state", "N/A"),
        "labels": [label["name"] for label in pr.get("labels", [])],
        "user": pr["user"]["login"],
        "body": pr.get("body", "")
    } 