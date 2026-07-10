"""Web crawler to scrape legal documents, metadata, and relationships from vbpl.vn."""
from __future__ import annotations

import re
import requests
from bs4 import BeautifulSoup
from pathlib import Path
import json
from configs import config

class VBPLCrawler:
    def __init__(self):
        self.base_url = config.crawler.base_url
        self.save_dir = Path(config.crawler.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        })

    def get_document_details(self, item_id: str) -> dict | None:
        """Fetch all details of a document: HTML content, Metadata, and Relationships."""
        try:
            content_html = self.fetch_content(item_id)
            if not content_html:
                print(f"[crawler] Content not found for ItemID: {item_id}")
                return None

            metadata = self.fetch_metadata(item_id)
            relationships = self.fetch_relationships(item_id)

            return {
                "id": item_id,
                "content_html": content_html,
                "metadata": metadata,
                "relationships": relationships
            }
        except Exception as e:
            print(f"[crawler] Error fetching ItemID {item_id}: {e}")
            return None

    def fetch_content(self, item_id: str) -> str | None:
        """Get the full text HTML content of the document."""
        url = f"{self.base_url}/TW/Pages/vbpq-toanvan.aspx?ItemID={item_id}"
        r = self.session.get(url, timeout=20)
        if r.status_code != 200:
            return None
        soup = BeautifulSoup(r.text, "lxml")
        
        # Look for the main content container in vbpl.vn
        content_div = soup.find("div", {"id": "toanvancontent"}) or soup.find("div", {"class": "content"})
        if content_div:
            return str(content_div)
        
        # Fallback to whole body if container not found
        return r.text

    def fetch_metadata(self, item_id: str) -> dict:
        """Get properties/metadata table of the document."""
        url = f"{self.base_url}/TW/Pages/vbpq-thuoctinh.aspx?ItemID={item_id}"
        meta = {
            "title": "",
            "loai_van_ban": "",
            "co_quan_ban_hanh": "",
            "ngay_ban_hanh": "",
            "ngay_co_hieu_luc": "",
            "ngay_het_hieu_luc": "",
            "linh_vuc": "",
            "tinh_trang_hieu_luc": ""
        }
        
        r = self.session.get(url, timeout=20)
        if r.status_code != 200:
            return meta

        soup = BeautifulSoup(r.text, "lxml")
        
        # Find document title
        title_div = soup.find("div", {"class": "titlevbpq"}) or soup.find("h1")
        if title_div:
            meta["title"] = title_div.get_text().strip()

        # Parse properties table
        table = soup.find("table", {"id": "tblThuocTinh"}) or soup.find("table")
        if table:
            rows = table.find_all("tr")
            for row in rows:
                cols = row.find_all(["td", "th"])
                if len(cols) >= 2:
                    key = cols[0].get_text().strip().lower()
                    val = cols[1].get_text().strip()
                    
                    if "loại văn bản" in key:
                        meta["loai_van_ban"] = val
                    elif "cơ quan ban hành" in key:
                        meta["co_quan_ban_hanh"] = val
                    elif "ngày ban hành" in key:
                        meta["ngay_ban_hanh"] = val
                    elif "ngày có hiệu lực" in key:
                        meta["ngay_co_hieu_luc"] = val
                    elif "ngày hết hiệu lực" in key:
                        meta["ngay_het_hieu_luc"] = val
                    elif "lĩnh vực" in key:
                        meta["linh_vuc"] = val
                    elif "tình trạng hiệu lực" in key:
                        meta["tinh_trang_hieu_luc"] = val
                        
        return meta

    def fetch_relationships(self, item_id: str) -> list[dict]:
        """Parse related documents (amended_by, references, replaces)."""
        url = f"{self.base_url}/TW/Pages/vbpq-vanbanliquan.aspx?ItemID={item_id}"
        relationships = []
        
        r = self.session.get(url, timeout=20)
        if r.status_code != 200:
            return relationships

        soup = BeautifulSoup(r.text, "lxml")
        
        # vbpl.vn structures relationships in lists/tables with specific headers
        # We search for links with ItemID to connect them in our graph
        links = soup.find_all("a", href=re.compile(r"ItemID=\d+"))
        for link in links:
            href = link.get("href", "")
            match = re.search(r"ItemID=(\d+)", href)
            if match:
                other_id = match.group(1)
                title = link.get_text().strip()
                
                # Determine relationship type by checking surrounding headers/text
                parent = link.find_parent("div")
                rel_type = "references" # default
                
                if parent:
                    parent_text = parent.get_text().lower()
                    if "sửa đổi" in parent_text or "được sửa đổi" in parent_text:
                        rel_type = "amended_by"
                    elif "thay thế" in parent_text or "bị thay thế" in parent_text:
                        rel_type = "replaces"

                relationships.append({
                    "doc_id": item_id,
                    "other_doc_id": other_id,
                    "relationship": rel_type,
                    "other_title": title
                })
                
        return relationships

    def save_crawled_doc(self, doc_data: dict) -> None:
        """Save crawled document to raw folder."""
        item_id = doc_data["id"]
        filepath = self.save_dir / f"doc_{item_id}.json"
        filepath.write_text(json.dumps(doc_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[crawler] Saved document {item_id} to {filepath}")


if __name__ == "__main__":
    # Test run crawling a specific document (e.g. Luật Đất Đai 2024 has ItemID: 164047 or similar on vbpl.vn)
    crawler = VBPLCrawler()
    test_id = "139198" # Sample ItemID on vbpl
    print(f"Testing crawler with ItemID: {test_id}...")
    data = crawler.get_document_details(test_id)
    if data:
        crawler.save_crawled_doc(data)
