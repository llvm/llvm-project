document.addEventListener("DOMContentLoaded", function() {
  const resizer = document.getElementById('resizer');
  const sidebar = document.querySelector('.sidebar');

  // Theme toggle
  const toggleBtn = document.getElementById('themeToggle');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      const currentTheme = document.documentElement.getAttribute('color-scheme') || 'light';
      const next = currentTheme === 'dark' ? 'light' : 'dark';
      if (typeof changeHighlightJS === 'function') changeHighlightJS(next);
      document.documentElement.setAttribute('color-scheme', next);
      localStorage.setItem('theme', next);
    });
  }

  // Mobile navigation drawer
  const menuBtn = document.querySelector('.mobile-menu-toggle');
  const backdrop = document.querySelector('.sidebar-backdrop');
  function setSidebarOpen(open) {
    document.body.classList.toggle('sidebar-open', open);
    if (menuBtn) {
      menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }
  }
  if (menuBtn && sidebar) {
    menuBtn.addEventListener('click', () => {
      const isOpen = document.body.classList.contains('sidebar-open');
      setSidebarOpen(!isOpen);
    });
    if (backdrop) {
      backdrop.addEventListener('click', () => setSidebarOpen(false));
    }
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && document.body.classList.contains('sidebar-open')) {
        setSidebarOpen(false);
        menuBtn.focus();
      }
    });
    sidebar.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        if (window.innerWidth <= 768) {
          setSidebarOpen(false);
        }
      });
    });
  }

  // Desktop sidebar resizer
  if (resizer && sidebar) {
    let isResizing = false;
    resizer.addEventListener('mousedown', () => { isResizing = true; });

    document.addEventListener('mousemove', (e) => {
      if (!isResizing)
        return;
      const newWidth = e.clientX;
      if (newWidth > 160 && newWidth < window.innerWidth - 200) {
        sidebar.style.width = `${newWidth}px`;
      }
    });

    document.addEventListener('mouseup', () => { isResizing = false; });
  }

  // Optional highlight.js (guarded for offline/blocked-CDN viewing)
  if (typeof hljs !== 'undefined') {
    document.querySelectorAll('pre code').forEach((el) => {
      hljs.highlightElement(el);
      el.classList.remove("hljs");
    });
  }

  // Copy Code Button (inline SVG, offline-safe and screen-reader accessible)
  const copyIconSVG = '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>';
  const checkIconSVG = '<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';

  document.querySelectorAll('pre, dt.sig-object').forEach((block) => {
    if (block.closest('a') || block.closest('.class-container') || block.closest('.summary-table') || block.closest('#Records') || block.closest('#Namespaces') || block.closest('#Index') || block.closest('.hero')) {
      return;
    }
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-code-btn';
    btn.setAttribute('aria-label', 'Copy code');
    btn.title = 'Copy code';
    btn.innerHTML = copyIconSVG;

    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const code = block.querySelector('code');
      const text = code ? code.innerText : block.innerText;
      navigator.clipboard.writeText(text).then(() => {
        btn.innerHTML = checkIconSVG;
        btn.classList.add('copied');
        btn.setAttribute('aria-label', 'Copied');
        setTimeout(() => {
          btn.innerHTML = copyIconSVG;
          btn.classList.remove('copied');
          btn.setAttribute('aria-label', 'Copy code');
        }, 1500);
      }).catch(err => {
        console.error('Failed to copy code: ', err);
      });
    });

    block.style.position = 'relative';
    block.appendChild(btn);
  });

  // Active TOC Highlighting (ScrollSpy)
  const tocLinks = document.querySelectorAll('.toc-list a');
  if (tocLinks.length > 0) {
    const sections = Array.from(document.querySelectorAll('.content section[id]'));
    function updateActiveTOC() {
      const scrollPos = window.scrollY || document.documentElement.scrollTop;
      const offset = 150;
      let currentSection = sections.length > 0 ? sections[0] : null;

      for (const section of sections) {
        if (section.offsetTop <= scrollPos + offset) {
          currentSection = section;
        }
      }

      if ((window.innerHeight + scrollPos) >= document.body.offsetHeight - 50) {
        if (sections.length > 0) {
          currentSection = sections[sections.length - 1];
        }
      }

      if (currentSection) {
        const id = currentSection.getAttribute('id');
        tocLinks.forEach(link => {
          if (link.getAttribute('href') === `#${id}`) {
            link.classList.add('active');
            link.setAttribute('aria-current', 'location');
          } else {
            link.classList.remove('active');
            link.removeAttribute('aria-current');
          }
        });
      }
    }

    window.addEventListener('scroll', updateActiveTOC, { passive: true });
    updateActiveTOC();
  }
});
