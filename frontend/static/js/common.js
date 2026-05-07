/**
 * 公共工具函数
 * 提供所有页面共享的 HTTP 请求、通知、导航等功能
 */

// ====== HTTP 请求 ======

async function request(url, method = 'GET', data = null) {
    const options = {
        method: method,
        headers: {
            'Content-Type': 'application/json'
        }
    };

    if (data && method !== 'GET') {
        options.body = JSON.stringify(data);
    }

    try {
        const response = await fetch(url, options);
        const result = await response.json();
        return result;
    } catch (error) {
        console.error('请求失败:', error);
        return { code: 500, msg: '网络异常，请检查服务器连接' };
    }
}


// ====== Toast 通知系统 (替代 alert) ======

function showToast(arg1, arg2, duration = 4000) {
    // 兼容两种调用方式: showToast(message, type) 和 showToast(type, message)
    let message, type;
    const typeNames = ['success', 'error', 'warning', 'info'];
    if (typeNames.includes(arg1)) {
        type = arg1;
        message = arg2 || '';
    } else {
        message = arg1 || '';
        type = typeNames.includes(arg2) ? arg2 : 'success';
    }
    const icons = {
        success: 'check-circle',
        error: 'exclamation-circle',
        warning: 'exclamation-triangle',
        info: 'info-circle'
    };
    const colors = {
        success: '#00B42A',
        error: '#F53F3F',
        warning: '#FF7D00',
        info: '#165DFF'
    };

    // 移除已有的 toast
    const existing = document.querySelectorAll('.toast-notification');
    if (existing.length > 3) {
        existing[0].remove();
    }

    const toast = document.createElement('div');
    toast.className = 'toast-notification';
    toast.innerHTML = `
        <i class="fas fa-${icons[type] || icons.info}"></i>
        <span>${escapeHtml(message)}</span>
    `;
    Object.assign(toast.style, {
        position: 'fixed',
        top: '80px',
        right: '24px',
        background: colors[type] || colors.info,
        color: 'white',
        padding: '12px 24px',
        borderRadius: '8px',
        boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
        zIndex: '9999',
        display: 'flex',
        alignItems: 'center',
        gap: '8px',
        fontSize: '14px',
        animation: 'toastSlideIn 0.3s ease',
        maxWidth: '500px',
        wordBreak: 'break-word'
    });

    document.body.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, duration);
}


function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}


// 兼容旧的 showAlert 函数
function showAlert(message, type) {
    if (typeof type === 'string' && type.toLowerCase() === 'danger') {
        type = 'error';
    }
    showToast(message, type || 'info');
}


// 确认对话框 (替代 confirm)
function showConfirm(message) {
    return new Promise((resolve) => {
        const overlay = document.createElement('div');
        overlay.className = 'confirm-overlay';
        Object.assign(overlay.style, {
            position: 'fixed',
            top: '0',
            left: '0',
            width: '100%',
            height: '100%',
            background: 'rgba(0,0,0,0.4)',
            zIndex: '9998',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            animation: 'fadeIn 0.2s ease'
        });

        const dialog = document.createElement('div');
        dialog.innerHTML = `
            <div style="background:white;border-radius:12px;padding:24px;min-width:300px;text-align:center;box-shadow:0 8px 24px rgba(0,0,0,0.16);">
                <p style="margin-bottom:20px;font-size:14px;color:#1D2129;">${escapeHtml(message)}</p>
                <button class="confirm-cancel" style="margin-right:12px;padding:8px 24px;border-radius:6px;border:1px solid #C9CDD4;background:white;cursor:pointer;">取消</button>
                <button class="confirm-ok" style="padding:8px 24px;border-radius:6px;border:none;background:#F53F3F;color:white;cursor:pointer;">确认</button>
            </div>
        `;

        overlay.appendChild(dialog.firstElementChild);
        document.body.appendChild(overlay);

        overlay.querySelector('.confirm-ok').onclick = () => {
            overlay.remove();
            resolve(true);
        };
        overlay.querySelector('.confirm-cancel').onclick = () => {
            overlay.remove();
            resolve(false);
        };
        overlay.onclick = (e) => {
            if (e.target === overlay) {
                overlay.remove();
                resolve(false);
            }
        };
    });
}

// 重写原生 alert 和 confirm
const _originalAlert = window.alert;
const _originalConfirm = window.confirm;

window.alert = function(message) {
    showToast(message, 'info', 5000);
};

window.confirm = async function(message) {
    return await showConfirm(message);
};


// ====== 导航栏激活状态 ======

document.addEventListener('DOMContentLoaded', function() {
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.nav-links a');

    navLinks.forEach(link => {
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
});


// ====== Toast 动画样式注入 ======

const toastStyle = document.createElement('style');
toastStyle.textContent = `
    @keyframes toastSlideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
`;
document.head.appendChild(toastStyle);
