"""
Shared authentication module for all applications
Supports optional login with session management
"""
import hashlib
import secrets
import sqlite3
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
import os

def _default_auth_db_path() -> str:
    """Prefer multi-node shared paths when configured."""
    explicit = os.getenv("AUTH_DB_PATH", "").strip()
    if explicit:
        return explicit
    shared = os.getenv("SHARED_DATA_DIR", "shared/database").strip() or "shared/database"
    return os.path.join(shared, "users.db")


class AuthManager:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or _default_auth_db_path()
        self._init_db()

    
    def _init_db(self):
        """Initialize the user database"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                session_token TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # API keys table (for registered users and 1-hr guest keys)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                key_prefix TEXT NOT NULL,
                api_key TEXT UNIQUE NOT NULL,
                label TEXT,
                is_guest INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP,
                revoked INTEGER DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def _hash_password(self, password: str) -> str:
        """Hash a password using SHA-256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def register_user(self, username: str, password: str) -> bool:
        """Register a new user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            password_hash = self._hash_password(password)
            cursor.execute(
                'INSERT INTO users (username, password_hash) VALUES (?, ?)',
                (username, password_hash)
            )
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            return False
    
    def login(self, username: str, password: str) -> Optional[str]:
        """Login user and return session token"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        password_hash = self._hash_password(password)
        
        cursor.execute(
            'SELECT id FROM users WHERE username = ? AND password_hash = ?',
            (username, password_hash)
        )
        result = cursor.fetchone()
        
        if result:
            user_id = result[0]
            session_token = secrets.token_urlsafe(32)
            expires_at = datetime.now() + timedelta(days=7)
            
            cursor.execute(
                'INSERT INTO sessions (user_id, session_token, expires_at) VALUES (?, ?, ?)',
                (user_id, session_token, expires_at)
            )
            conn.commit()
            conn.close()
            return session_token
        
        conn.close()
        return None
    
    def validate_session(self, session_token: str) -> Optional[int]:
        """Validate session token and return user_id"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT user_id FROM sessions WHERE session_token = ? AND expires_at > ?',
            (session_token, datetime.now())
        )
        result = cursor.fetchone()
        conn.close()
        
        return result[0] if result else None
    
    def logout(self, session_token: str):
        """Logout user by removing session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM sessions WHERE session_token = ?', (session_token,))
        conn.commit()
        conn.close()
    
    def get_username(self, user_id: int) -> Optional[str]:
        """Get username from user_id"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT username FROM users WHERE id = ?', (user_id,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None

    def create_api_key(
        self,
        user_id: Optional[int] = None,
        label: str = "",
        ttl_seconds: Optional[int] = None,
        is_guest: bool = False,
        prefix: str = "sk-ide",
    ) -> Dict[str, Any]:
        """Generate and store an API key for a user or guest."""
        now = datetime.now()
        expires_at = (
            (now + timedelta(seconds=int(ttl_seconds)))
            if ttl_seconds is not None
            else None
        )
        raw_token = secrets.token_urlsafe(24)
        full_key = f"{prefix}-{raw_token}"
        key_prefix = full_key[:12] + "..."
        clean_label = (label or "").strip() or (
            "Guest 1-hr Key" if is_guest else "API Key"
        )

        created_str = now.isoformat(sep=" ", timespec="seconds")
        expires_str = (
            expires_at.isoformat(sep=" ", timespec="seconds")
            if expires_at is not None
            else None
        )

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''
            INSERT INTO api_keys (
                user_id, key_prefix, api_key, label, is_guest, created_at, expires_at, revoked
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
            ''',
            (
                user_id,
                key_prefix,
                full_key,
                clean_label,
                1 if is_guest else 0,
                created_str,
                expires_str,
            ),
        )
        key_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return {
            "id": key_id,
            "user_id": user_id,
            "api_key": full_key,
            "key_prefix": key_prefix,
            "label": clean_label,
            "is_guest": bool(is_guest),
            "created_at": created_str,
            "expires_at": expires_str,
            "ttl_seconds": int(ttl_seconds) if ttl_seconds is not None else None,
            "expired": False,
        }

    def create_guest_api_key(
        self, ttl_seconds: int = 3600, prefix: str = "sk-guest"
    ) -> Dict[str, Any]:
        """Create a temporary guest API key (default 1 hour)."""
        return self.create_api_key(
            user_id=None,
            label="Guest 1-hr Key",
            ttl_seconds=ttl_seconds,
            is_guest=True,
            prefix=prefix,
        )

    def validate_api_key(self, api_key: str) -> bool:
        """Validate an API key against stored user/guest keys."""
        if not api_key:
            return False
        now_str = datetime.now().isoformat(sep=" ", timespec="seconds")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''
            SELECT id FROM api_keys
            WHERE api_key = ?
              AND revoked = 0
              AND (expires_at IS NULL OR expires_at > ?)
            ''',
            (api_key, now_str),
        )
        row = cursor.fetchone()
        conn.close()
        return row is not None

    def list_user_api_keys(self, user_id: int) -> List[Dict[str, Any]]:
        """List non-revoked API keys for a registered user."""
        if not user_id:
            return []
        now_str = datetime.now().isoformat(sep=" ", timespec="seconds")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            '''
            SELECT id, api_key, key_prefix, label, is_guest, created_at, expires_at
            FROM api_keys
            WHERE user_id = ? AND revoked = 0
            ORDER BY id DESC
            ''',
            (user_id,),
        )
        rows = cursor.fetchall()
        conn.close()

        keys: List[Dict[str, Any]] = []
        for r in rows:
            exp = r[6]
            expired = bool(exp and exp <= now_str)
            keys.append(
                {
                    "id": r[0],
                    "api_key": r[1],
                    "key_prefix": r[2],
                    "label": r[3] or "API Key",
                    "is_guest": bool(r[4]),
                    "created_at": r[5],
                    "expires_at": exp,
                    "expired": expired,
                }
            )
        return keys

    def get_api_keys_by_ids(self, key_ids: List[int]) -> List[Dict[str, Any]]:
        """Retrieve non-revoked API keys by ID list (e.g., for guest session keys)."""
        if not key_ids:
            return []
        now_str = datetime.now().isoformat(sep=" ", timespec="seconds")
        placeholders = ",".join("?" for _ in key_ids)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            f'''
            SELECT id, api_key, key_prefix, label, is_guest, created_at, expires_at
            FROM api_keys
            WHERE id IN ({placeholders}) AND revoked = 0
            ORDER BY id DESC
            ''',
            tuple(key_ids),
        )
        rows = cursor.fetchall()
        conn.close()

        keys: List[Dict[str, Any]] = []
        for r in rows:
            exp = r[6]
            expired = bool(exp and exp <= now_str)
            keys.append(
                {
                    "id": r[0],
                    "api_key": r[1],
                    "key_prefix": r[2],
                    "label": r[3] or "Guest 1-hr Key",
                    "is_guest": bool(r[4]),
                    "created_at": r[5],
                    "expires_at": exp,
                    "expired": expired,
                }
            )
        return keys

    def revoke_api_key(self, key_id: int, user_id: Optional[int] = None) -> bool:
        """Revoke an API key by id (scoped to user_id when provided)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        if user_id is not None:
            cursor.execute(
                'UPDATE api_keys SET revoked = 1 WHERE id = ? AND user_id = ? AND revoked = 0',
                (key_id, user_id),
            )
        else:
            cursor.execute(
                'UPDATE api_keys SET revoked = 1 WHERE id = ? AND is_guest = 1 AND revoked = 0',
                (key_id,),
            )
        changed = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return changed
