"""
Shared Web UI & API key management routes for IDE Assistant servers.
Provides Login, Register, Guest (1-hr API key), and API key generation/revocation.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Optional, Tuple
from flask import Flask, jsonify, request, send_from_directory, session

from .auth import AuthManager

GUEST_KEY_TTL_SECONDS = 3600  # 1 hour


def _resolve_session_identity(
    auth_manager: AuthManager,
) -> Tuple[Optional[int], Optional[str], bool]:
    """Return (user_id, username, is_guest) from Flask session or X-Session-Token."""
    token = session.get("session_token") or request.headers.get("X-Session-Token")
    if token:
        user_id = auth_manager.validate_session(token)
        if user_id is not None:
            username = session.get("username") or auth_manager.get_username(user_id)
            return user_id, username, False

    if session.get("is_guest"):
        return None, session.get("username") or "Guest", True

    return None, None, False


def register_ide_ui_routes(
    app: Flask,
    auth_manager: AuthManager,
    static_dir: str,
    *,
    key_prefix: str = "sk-ide",
    default_model: str = "",
) -> None:
    """Attach static Web UI routes and Auth / API-Key endpoints to an IDE Flask app."""
    app.config.setdefault("PERMANENT_SESSION_LIFETIME", timedelta(days=7))

    @app.route("/", methods=["GET"])
    def index_page():
        return send_from_directory(static_dir, "index.html")

    @app.route("/index.html", methods=["GET"])
    def index_html_page():
        return send_from_directory(static_dir, "index.html")

    @app.route("/style.css", methods=["GET"])
    def style_css():
        return send_from_directory(static_dir, "style.css")

    @app.route("/app.js", methods=["GET"])
    def app_js():
        return send_from_directory(static_dir, "app.js")

    @app.route("/api/auth/register", methods=["POST"])
    def register():
        data = request.json or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        if not username or not password:
            return jsonify({"error": "Username and password required"}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters"}), 400
        if auth_manager.register_user(username, password):
            return jsonify({"message": "Registration successful"}), 201
        return jsonify({"error": "Username already exists"}), 409

    @app.route("/api/auth/login", methods=["POST"])
    def login():
        data = request.json or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        session_token = auth_manager.login(username, password)
        if session_token:
            user_id = auth_manager.validate_session(session_token)
            session.clear()
            session["session_token"] = session_token
            session["user_id"] = user_id
            session["username"] = username
            session["is_guest"] = False
            session.permanent = True
            return (
                jsonify(
                    {
                        "message": "Login successful",
                        "session_token": session_token,
                        "username": username,
                        "is_guest": False,
                    }
                ),
                200,
            )
        return jsonify({"error": "Invalid credentials"}), 401

    @app.route("/api/auth/guest", methods=["POST"])
    def guest():
        session.clear()
        session["username"] = "Guest"
        session["user_id"] = None
        session["is_guest"] = True
        session.permanent = True

        key_info = auth_manager.create_guest_api_key(
            ttl_seconds=GUEST_KEY_TTL_SECONDS,
            prefix=f"{key_prefix}-guest",
        )
        session["guest_key_ids"] = [key_info["id"]]

        return (
            jsonify(
                {
                    "message": "Guest session started with 1-hour API key",
                    "username": "Guest",
                    "is_guest": True,
                    "ttl_seconds": GUEST_KEY_TTL_SECONDS,
                    "api_key": key_info,
                }
            ),
            200,
        )

    @app.route("/api/auth/logout", methods=["POST"])
    def logout():
        token = session.get("session_token")
        if token:
            auth_manager.logout(token)
        session.clear()
        return jsonify({"message": "Logged out"}), 200

    @app.route("/api/auth/session", methods=["GET"])
    def auth_session():
        user_id, username, is_guest = _resolve_session_identity(auth_manager)
        if user_id is None and not is_guest:
            return jsonify({"authenticated": False}), 200
        return (
            jsonify(
                {
                    "authenticated": True,
                    "username": username,
                    "is_guest": is_guest,
                    "default_model": default_model,
                    "guest_ttl_seconds": GUEST_KEY_TTL_SECONDS if is_guest else None,
                }
            ),
            200,
        )

    @app.route("/api/keys", methods=["GET"])
    def list_keys():
        user_id, _username, is_guest = _resolve_session_identity(auth_manager)
        if user_id is not None:
            keys = auth_manager.list_user_api_keys(user_id)
            return jsonify({"keys": keys, "is_guest": False}), 200
        if is_guest:
            guest_ids = list(session.get("guest_key_ids") or [])
            keys = auth_manager.get_api_keys_by_ids(guest_ids)
            return (
                jsonify(
                    {
                        "keys": keys,
                        "is_guest": True,
                        "ttl_seconds": GUEST_KEY_TTL_SECONDS,
                    }
                ),
                200,
            )
        return jsonify({"error": "Not authenticated"}), 401

    @app.route("/api/keys", methods=["POST"])
    def generate_key():
        user_id, _username, is_guest = _resolve_session_identity(auth_manager)
        data = request.json or {}
        label = (data.get("label") or "").strip()

        if user_id is not None:
            key_info = auth_manager.create_api_key(
                user_id=user_id,
                label=label or "IDE API Key",
                ttl_seconds=None,
                is_guest=False,
                prefix=key_prefix,
            )
            return jsonify({"api_key": key_info}), 201

        if is_guest:
            key_info = auth_manager.create_api_key(
                user_id=None,
                label=label or "Guest 1-hr Key",
                ttl_seconds=GUEST_KEY_TTL_SECONDS,
                is_guest=True,
                prefix=f"{key_prefix}-guest",
            )
            guest_ids = list(session.get("guest_key_ids") or [])
            guest_ids.insert(0, key_info["id"])
            session["guest_key_ids"] = guest_ids
            return jsonify({"api_key": key_info}), 201

        return jsonify({"error": "Not authenticated"}), 401

    @app.route("/api/keys/<int:key_id>", methods=["DELETE"])
    def revoke_key(key_id: int):
        user_id, _username, is_guest = _resolve_session_identity(auth_manager)
        if user_id is not None:
            if auth_manager.revoke_api_key(key_id, user_id=user_id):
                return jsonify({"message": "API key revoked", "id": key_id}), 200
            return jsonify({"error": "API key not found"}), 404

        if is_guest:
            guest_ids = list(session.get("guest_key_ids") or [])
            if key_id in guest_ids and auth_manager.revoke_api_key(key_id, user_id=None):
                session["guest_key_ids"] = [i for i in guest_ids if i != key_id]
                return jsonify({"message": "API key revoked", "id": key_id}), 200
            return jsonify({"error": "API key not found"}), 404

        return jsonify({"error": "Not authenticated"}), 401

