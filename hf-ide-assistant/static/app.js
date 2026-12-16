// IDE Assistant Web UI - Authentication & API Key Management
let isGuestSession = false;

function showTab(tabName, evt) {
    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.classList.remove('active');
    });
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        btn.classList.remove('active');
    });

    const targetTab = document.getElementById(tabName + '-tab');
    if (targetTab) {
        targetTab.classList.add('active');
    }
    if (evt && evt.target) {
        evt.target.classList.add('active');
    } else {
        const idx = tabName === 'login' ? 0 : tabName === 'register' ? 1 : 2;
        const buttons = document.querySelectorAll('.tab-btn');
        if (buttons[idx]) buttons[idx].classList.add('active');
    }
    clearAuthMessage();
}

function showMessage(message, type) {
    const msgDiv = document.getElementById('auth-message');
    if (!msgDiv) return;
    msgDiv.textContent = message;
    msgDiv.className = type;
}

function clearAuthMessage() {
    const msgDiv = document.getElementById('auth-message');
    if (!msgDiv) return;
    msgDiv.textContent = '';
    msgDiv.className = '';
}

function showKeysMessage(message, type) {
    const msgDiv = document.getElementById('keys-message');
    if (!msgDiv) return;
    msgDiv.textContent = message;
    msgDiv.className = type;
    setTimeout(() => {
        if (msgDiv.textContent === message) {
            msgDiv.textContent = '';
            msgDiv.className = '';
        }
    }, 4000);
}

async function login() {
    const username = document.getElementById('login-username').value.trim();
    const password = document.getElementById('login-password').value;

    if (!username || !password) {
        showMessage('Username and password are required', 'error');
        return;
    }

    try {
        const response = await fetch('/api/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password }),
            credentials: 'include',
        });
        const data = await response.json();

        if (response.ok) {
            showMessage('Login successful!', 'success');
            setTimeout(() => showKeysInterface(data.username, false), 300);
        } else {
            showMessage(data.error || 'Login failed', 'error');
        }
    } catch (error) {
        showMessage('Connection error', 'error');
    }
}

async function register() {
    const username = document.getElementById('register-username').value.trim();
    const password = document.getElementById('register-password').value;
    const confirm = document.getElementById('register-confirm').value;

    if (!username || !password) {
        showMessage('Username and password are required', 'error');
        return;
    }
    if (password !== confirm) {
        showMessage('Passwords do not match', 'error');
        return;
    }
    if (password.length < 6) {
        showMessage('Password must be at least 6 characters', 'error');
        return;
    }

    try {
        const response = await fetch('/api/auth/register', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password }),
        });
        const data = await response.json();

        if (response.ok) {
            showTab('login');
            showMessage('Registration successful! Please login.', 'success');
        } else {
            showMessage(data.error || 'Registration failed', 'error');
        }
    } catch (error) {
        showMessage('Connection error', 'error');
    }
}

async function guestLogin() {
    try {
        const response = await fetch('/api/auth/guest', {
            method: 'POST',
            credentials: 'include',
        });
        const data = await response.json();

        if (response.ok) {
            await showKeysInterface(data.username || 'Guest', true);
            showKeysMessage('1-hour guest API key generated!', 'success');
        } else {
            showMessage(data.error || 'Error starting guest session', 'error');
        }
    } catch (error) {
        showMessage('Connection error', 'error');
    }
}

async function logout() {
    try {
        await fetch('/api/auth/logout', {
            method: 'POST',
            credentials: 'include',
        });
    } catch (error) {
        console.error('Logout error:', error);
    }
    isGuestSession = false;
    document.getElementById('keys-container').style.display = 'none';
    document.getElementById('auth-container').style.display = 'block';
    document.getElementById('keys-list').innerHTML = '';
    clearAuthMessage();
}

async function showKeysInterface(username, isGuest) {
    isGuestSession = Boolean(isGuest);
    document.getElementById('auth-container').style.display = 'none';
    document.getElementById('keys-container').style.display = 'block';
    document.getElementById('username-display').textContent = isGuestSession
        ? `${username} (1-hr Guest Mode)`
        : username;
    document.getElementById('base-url-display').textContent = `${window.location.origin}/v1`;

    const hintEl = document.getElementById('key-mode-hint');
    const genBtn = document.getElementById('generate-btn');
    if (isGuestSession) {
        hintEl.textContent = 'Guest mode keys are valid for 1 hour from creation.';
        genBtn.textContent = 'Generate 1-Hr Key';
    } else {
        hintEl.textContent = 'Generate personal API keys for Cline, Cursor, or Continue.';
        genBtn.textContent = 'Generate API Key';
    }

    await loadApiKeys();
}

async function loadApiKeys() {
    const listDiv = document.getElementById('keys-list');
    try {
        const response = await fetch('/api/keys', { credentials: 'include' });
        if (!response.ok) {
            listDiv.innerHTML = '<div class="empty-keys">Unable to load API keys.</div>';
            return;
        }
        const data = await response.json();
        renderKeysList(data.keys || []);
    } catch (error) {
        listDiv.innerHTML = '<div class="empty-keys">Error loading API keys.</div>';
    }
}

function renderKeysList(keys) {
    const listDiv = document.getElementById('keys-list');
    listDiv.innerHTML = '';

    if (!keys.length) {
        listDiv.innerHTML = '<div class="empty-keys">No API keys yet. Click "Generate API Key" above to create one.</div>';
        return;
    }

    keys.forEach((item) => {
        const card = document.createElement('div');
        card.className = 'key-card';

        const top = document.createElement('div');
        top.className = 'key-card-top';

        const labelSpan = document.createElement('span');
        labelSpan.className = 'key-label-title';
        labelSpan.textContent = item.label || 'API Key';

        const badge = document.createElement('span');
        if (item.expired) {
            badge.className = 'badge badge-expired';
            badge.textContent = 'Expired';
        } else if (item.is_guest) {
            badge.className = 'badge badge-guest';
            badge.textContent = '1-Hour Guest Key';
        } else {
            badge.className = 'badge badge-active';
            badge.textContent = 'Active';
        }
        top.appendChild(labelSpan);
        top.appendChild(badge);

        const valueRow = document.createElement('div');
        valueRow.className = 'key-value-row';

        const codeEl = document.createElement('code');
        codeEl.textContent = item.api_key;

        const actions = document.createElement('div');
        actions.className = 'key-actions';

        const copyBtn = document.createElement('button');
        copyBtn.className = 'secondary-btn';
        copyBtn.textContent = 'Copy';
        copyBtn.onclick = () => copyText(item.api_key, 'API key copied to clipboard!');

        const revokeBtn = document.createElement('button');
        revokeBtn.className = 'danger-btn';
        revokeBtn.textContent = 'Revoke';
        revokeBtn.onclick = () => revokeApiKey(item.id);

        actions.appendChild(copyBtn);
        actions.appendChild(revokeBtn);

        valueRow.appendChild(codeEl);
        valueRow.appendChild(actions);

        const meta = document.createElement('div');
        meta.className = 'key-meta';

        const createdSpan = document.createElement('span');
        createdSpan.textContent = `Created: ${item.created_at || '-'}`;

        const expiresSpan = document.createElement('span');
        expiresSpan.textContent = item.expires_at
            ? `Expires: ${item.expires_at} (1-hr TTL)`
            : 'Expires: Never';

        meta.appendChild(createdSpan);
        meta.appendChild(expiresSpan);

        card.appendChild(top);
        card.appendChild(valueRow);
        card.appendChild(meta);
        listDiv.appendChild(card);
    });
}

async function generateApiKey() {
    const labelInput = document.getElementById('key-label');
    const label = labelInput ? labelInput.value.trim() : '';

    try {
        const response = await fetch('/api/keys', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ label }),
            credentials: 'include',
        });
        const data = await response.json();

        if (response.ok) {
            if (labelInput) labelInput.value = '';
            showKeysMessage(
                isGuestSession
                    ? 'New 1-hour guest API key generated!'
                    : 'New API key generated!',
                'success'
            );
            await loadApiKeys();
        } else {
            showKeysMessage(data.error || 'Failed to generate API key', 'error');
        }
    } catch (error) {
        showKeysMessage('Connection error', 'error');
    }
}

async function revokeApiKey(keyId) {
    try {
        const response = await fetch(`/api/keys/${keyId}`, {
            method: 'DELETE',
            credentials: 'include',
        });
        if (response.ok) {
            showKeysMessage('API key revoked.', 'info');
            await loadApiKeys();
        } else {
            const data = await response.json();
            showKeysMessage(data.error || 'Failed to revoke key', 'error');
        }
    } catch (error) {
        showKeysMessage('Connection error', 'error');
    }
}

async function copyText(text, message) {
    try {
        await navigator.clipboard.writeText(text);
        showKeysMessage(message, 'success');
    } catch (err) {
        showKeysMessage('Copy failed — please copy manually.', 'error');
    }
}

function copyBaseUrl() {
    copyText(`${window.location.origin}/v1`, 'Base URL copied to clipboard!');
}

document.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch('/api/auth/session', { credentials: 'include' });
        if (response.ok) {
            const data = await response.json();
            if (data && data.authenticated) {
                await showKeysInterface(data.username, data.is_guest);
            }
        }
    } catch (err) {
        // Not logged in yet
    }
});


