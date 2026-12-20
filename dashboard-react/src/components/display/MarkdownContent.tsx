import { memo, useCallback, useEffect, useMemo, useRef } from 'react';
import { copyToClipboard } from '../../utils/clipboard';
import DOMPurify from 'dompurify';
import { Marked } from 'marked';
import hljs from 'highlight.js';
import katex from 'katex';
import styled from 'styled-components';
import { useSkulkTranslation, type SkulkTranslate } from '../../i18n/tolgee';

/**
 * Restrict rendered href/src URIs to http(s), mailto, or relative paths so
 * untrusted markdown cannot emit javascript:, data:, or vbscript: links.
 */
const SAFE_MARKDOWN_URI_REGEXP =
  /^(?:(?:https?|mailto):|[^a-z]|[a-z+.-]+(?:[^a-z+.:-]|$))/i;

const MARKDOWN_SANITIZE_CONFIG = {
  USE_PROFILES: { html: true, mathMl: true, svg: true },
  ADD_TAGS: ['button'],
  ADD_ATTR: ['data-code', 'tabindex', 'aria-hidden'],
  FORBID_TAGS: [
    'style',
    'iframe',
    'object',
    'embed',
    'form',
    'input',
    'textarea',
    'select',
    'meta',
    'link',
    'base',
    'foreignObject',
  ],
  FORBID_ATTR: ['srcdoc'],
  ALLOWED_URI_REGEXP: SAFE_MARKDOWN_URI_REGEXP,
};

/**
 * Strip inline `style` attributes from untrusted Markdown HTML before KaTeX
 * renders so assistant output cannot inject overlay positioning (`position:fixed`),
 * while the post-KaTeX pass preserves KaTeX's own layout styles.
 */
const INITIAL_MARKDOWN_SANITIZE_CONFIG = {
  ...MARKDOWN_SANITIZE_CONFIG,
  FORBID_ATTR: [...MARKDOWN_SANITIZE_CONFIG.FORBID_ATTR, 'style'],
};

export interface MarkdownContentProps {
  content: string;
  className?: string;
  /** True while tokens are actively streaming into this message. */
  isStreaming?: boolean;
}

/* ================================================================
   Markdown + LaTeX processing
   ================================================================ */

interface ProcessedMarkdown {
  html: string;
}

const MAX_HIGHLIGHT_CACHE_ENTRIES = 256;
const highlightCache = new Map<string, string>();
const COMMON_AUTO_LANGUAGES = [
  'python', 'typescript', 'javascript', 'rust', 'bash', 'json', 'yaml', 'sql',
  'xml', 'css', 'go', 'cpp', 'c', 'java', 'markdown', 'ini', 'diff', 'dockerfile',
  'swift', 'shell',
];

function cachedHighlight(text: string, lang: string | null | undefined, allowAuto: boolean): string {
  const normalizedLang = lang?.trim() || '';
  const hasKnownLang = Boolean(normalizedLang && hljs.getLanguage(normalizedLang));
  if (!hasKnownLang && !allowAuto) {
    return escapeHtml(text);
  }
  const cacheKey = `${hasKnownLang ? normalizedLang : '*'}\0${text}`;
  const cached = highlightCache.get(cacheKey);
  if (cached !== undefined) {
    return cached;
  }
  let highlighted: string;
  try {
    highlighted = hasKnownLang
      ? hljs.highlight(text, { language: normalizedLang }).value
      : hljs.highlightAuto(text, COMMON_AUTO_LANGUAGES).value;
  } catch {
    highlighted = escapeHtml(text);
  }
  if (highlightCache.size >= MAX_HIGHLIGHT_CACHE_ENTRIES) {
    const oldestKey = highlightCache.keys().next().value;
    if (oldestKey !== undefined) highlightCache.delete(oldestKey);
  }
  highlightCache.set(cacheKey, highlighted);
  return highlighted;
}

function hasUnclosedCodeFence(content: string): boolean {
  const matches = content.match(/(?:^|\n)[ \t]{0,3}(?:```|~~~)/g);
  return Boolean(matches && matches.length % 2 === 1);
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function processMarkdown(content: string, t: SkulkTranslate, isStreaming = false): ProcessedMarkdown {
  const mathExpressions = new Map<string, { content: string; displayMode: boolean }>();
  let mathCounter = 0;

  // --- LaTeX preprocessing ---
  function preprocessLaTeX(text: string): string {
    // Fast path: skip LaTeX regex passes when neither '$' nor '\begin{' / '\doc' appears.
    if (!text.includes('$') && !text.includes('\\')) {
      return text;
    }
    // Protect code blocks
    const codeBlocks: string[] = [];
    let processed = text.replace(/```[\s\S]*?```/g, (match) => {
      codeBlocks.push(match);
      return `%%CODE_PLACEHOLDER_${codeBlocks.length - 1}%%`;
    });

    // Remove LaTeX document commands
    processed = processed.replace(/\\(documentclass|usepackage|begin\{document\}|end\{document\}|maketitle|require)\{[^}]*\}/g, '');

    // Handle display math environments
    const displayEnvs = ['align', 'align\\*', 'equation', 'equation\\*', 'gather', 'gather\\*', 'multline', 'multline\\*', 'split', 'cases'];
    for (const env of displayEnvs) {
      const re = new RegExp(`\\\\begin\\{${env}\\}([\\s\\S]*?)\\\\end\\{${env}\\}`, 'g');
      processed = processed.replace(re, (_, inner) => {
        const key = `%%MATH_${mathCounter++}%%`;
        mathExpressions.set(key, { content: `\\begin{${env.replace('\\*', '*')}}${inner}\\end{${env.replace('\\*', '*')}}`, displayMode: true });
        return key;
      });
    }

    // Extract display math ($$...$$)
    processed = processed.replace(/\$\$([\s\S]*?)\$\$/g, (_, inner) => {
      const key = `%%MATH_${mathCounter++}%%`;
      mathExpressions.set(key, { content: inner.trim(), displayMode: true });
      return key;
    });

    // Extract inline math ($...$) — skip currency patterns
    processed = processed.replace(/(?<!\$)\$(?!\$)(?!\d)((?:[^$\\]|\\.)+?)\$/g, (_, inner) => {
      const key = `%%MATH_${mathCounter++}%%`;
      mathExpressions.set(key, { content: inner.trim(), displayMode: false });
      return key;
    });

    // Restore code blocks
    for (let i = 0; i < codeBlocks.length; i++) {
      processed = processed.replace(`%%CODE_PLACEHOLDER_${i}%%`, codeBlocks[i]);
    }

    return processed;
  }

  // --- Marked setup ---
  const preprocessed = preprocessLaTeX(content);
  const copyLabel = escapeHtml(t('markdown.copy', 'Copy'));
  const trailingFenceOpen = isStreaming && hasUnclosedCodeFence(preprocessed);
  // Count code blocks only when a trailing fence is actively growing so earlier
  // closed blocks keep cached syntax highlighting while the live block stays fast.
  let openTrailingCodeText: string | null = null;
  if (trailingFenceOpen) {
    // The opening fence is the last fence LINE; a fence-like string inside the
    // code (for example `pattern = "~~~"`) must not be taken for it.
    let lastFenceIdx = -1;
    for (const match of preprocessed.matchAll(/(?:^|\n)[ \t]{0,3}(?:```|~~~)/g)) lastFenceIdx = match.index + match[0].length - 3;
    if (lastFenceIdx !== -1) {
      const newlineIdx = preprocessed.indexOf('\n', lastFenceIdx);
      openTrailingCodeText = newlineIdx === -1 ? '' : preprocessed.slice(newlineIdx + 1);
    }
  }

  const marked = new Marked();
  marked.use({
    renderer: {
      code({ text, lang }: { text: string; lang?: string | null }) {
        const isLiveTrailingBlock = trailingFenceOpen
          && openTrailingCodeText !== null
          // Marked drops the block's trailing newline from its text.
          && text.replace(/\n+$/, '') === openTrailingCodeText.replace(/\n+$/, '');
        const highlighted = isLiveTrailingBlock
          ? escapeHtml(text)
          : cachedHighlight(text, lang, !isStreaming);
        const langLabel = escapeHtml(lang || 'code');
        return `<div class="mc-code-block"><div class="mc-code-header"><span class="mc-code-lang">${langLabel}</span><button class="mc-copy-btn" data-code="${encodeURIComponent(text)}">${copyLabel}</button></div><pre><code class="hljs">${highlighted}</code></pre></div>`;
      },
      codespan({ text }: { text: string }) {
        const escaped = escapeHtml(text);
        return `<code class="mc-inline-code">${escaped}</code>`;
      },
    },
  });

  // Process
  let html = DOMPurify.sanitize(
    marked.parse(preprocessed) as string,
    INITIAL_MARKDOWN_SANITIZE_CONFIG,
  );

  if (mathExpressions.size === 0) {
    return { html };
  }

  // Render math expressions
  for (const [key, { content: mathContent, displayMode }] of mathExpressions) {
    let rendered: string;
    try {
      rendered = katex.renderToString(mathContent, {
        displayMode,
        throwOnError: false,
        trust: false,
      });
    } catch {
      rendered = `<span class="mc-math-error">${displayMode ? '$$' : '$'}${escapeHtml(mathContent)}${displayMode ? '$$' : '$'}</span>`;
    }

    if (displayMode) {
      rendered = `<div class="mc-math-display" tabindex="0">${rendered}</div>`;
    } else {
      rendered = `<span class="mc-math-inline">${rendered}</span>`;
    }
    html = html.replace(key, () => rendered);
  }

  return { html: DOMPurify.sanitize(html, MARKDOWN_SANITIZE_CONFIG) };
}

/* ================================================================
   Styles
   ================================================================ */

const Container = styled.div`
  min-width: 0; max-width: 100%;
  overflow-wrap: anywhere;
  line-height: 1.6;
  color: ${({ theme }) => theme.colors.body};
  font-size: 14px;

  /* Headings */
  h1, h2 { color: ${({ theme }) => theme.colors.accentText}; }
  h1 { font-size: 1.5em; margin: 16px 0 8px; }
  h2 { font-size: 1.3em; margin: 14px 0 6px; }
  h3, h4, h5, h6 { margin: 12px 0 4px; }

  /* Paragraphs */
  p { margin: 8px 0; }

  /* Links */
  a { color: ${({ theme }) => theme.colors.accentText}; text-decoration: underline; }

  /* Lists */
  ul, ol { padding-left: 20px; margin: 8px 0; }
  li { margin: 4px 0; }

  /* Blockquotes */
  blockquote {
    border-left: 3px solid ${({ theme }) => theme.colors.goldDim};
    background: ${({ theme }) => theme.colors.goldBg};
    padding: 8px 12px;
    margin: 8px 0;
    color: ${({ theme }) => theme.colors.body};
  }

  /* Tables */
  table { width: 100%; border-collapse: collapse; margin: 8px 0; }
  th { background: ${({ theme }) => theme.colors.goldBg}; text-align: left; }
  th, td { border: 1px solid ${({ theme }) => theme.colors.border}; padding: 6px 10px; font-size: ${({ theme }) => theme.fontSizes.tableBody}; }

  /* Inline code */
  .mc-inline-code {
    background: ${({ theme }) => theme.colors.goldBg};
    border: 1px solid ${({ theme }) => theme.colors.goldBg};
    border-radius: 3px;
    padding: 1px 5px;
    font-family: ${({ theme }) => theme.fonts.mono};
    font-size: 0.9em;
    color: ${({ theme }) => theme.colors.accentText};
  }

  /* Code blocks */
  .mc-code-block {
    background: ${({ theme }) => theme.colors.shadow};
    border: 1px solid ${({ theme }) => theme.colors.goldDim};
    border-radius: ${({ theme }) => theme.radii.md};
    margin: 12px 0;
    overflow: hidden;
  }

  .mc-code-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 12px;
    background: ${({ theme }) => theme.colors.goldBg};
    border-bottom: 1px solid ${({ theme }) => theme.colors.goldBg};
  }

  .mc-code-lang {
    font-size: ${({ theme }) => theme.fontSizes.label};
    font-family: ${({ theme }) => theme.fonts.mono};
    color: ${({ theme }) => theme.colors.accentText};
  }

  .mc-copy-btn {
    all: unset;
    cursor: pointer;
    font-size: ${({ theme }) => theme.fontSizes.label};
    font-family: ${({ theme }) => theme.fonts.mono};
    color: ${({ theme }) => theme.colors.body};
    transition: color 0.15s;
    &:hover { color: ${({ theme }) => theme.colors.accentText}; }
  }

  pre {
    margin: 0;
    padding: 10px 12px;
    overflow-x: auto;
    font-family: ${({ theme }) => theme.fonts.mono};
    font-size: 12px;
    line-height: 1.6;
  }

  code.hljs { background: transparent; }

  /* Highlight.js dark theme overrides */
  .hljs-keyword, .hljs-selector-tag { color: ${({ theme }) => theme.colors.accentText}; }
  .hljs-string, .hljs-attr { color: ${({ theme }) => theme.colors.accentText}; }
  .hljs-number, .hljs-literal { color: ${({ theme }) => theme.colors.healthy}; }
  .hljs-built_in, .hljs-function { color: ${({ theme }) => theme.colors.accentText}; }
  .hljs-comment { color: ${({ theme }) => theme.colors.accentText}; font-style: italic; }
  .hljs-title { color: ${({ theme }) => theme.colors.accentText}; }
  .hljs-type { color: ${({ theme }) => theme.colors.accentText}; }
  .hljs-params { color: ${({ theme }) => theme.colors.text}; }

  /* Math */
  .mc-math-display {
    margin: 12px 0;
    padding: 12px;
    border: 1px solid ${({ theme }) => theme.colors.goldBg};
    border-radius: ${({ theme }) => theme.radii.md};
    overflow-x: auto;
  }

  .mc-math-inline {
    display: inline;
  }

  .mc-math-error {
    color: ${({ theme }) => theme.colors.error};
    font-family: ${({ theme }) => theme.fonts.mono};
    font-size: ${({ theme }) => theme.fontSizes.sm};
    background: ${({ theme }) => theme.colors.errorBg};
    padding: 2px 6px;
    border-radius: 3px;
  }

  /* KaTeX color overrides */
  .katex { color: ${({ theme }) => theme.colors.text}; }
  .katex .delimsizing, .katex .mord { color: ${({ theme }) => theme.colors.body}; }
`;

/* ================================================================
   Component
   ================================================================ */

export const MarkdownContent = memo(function MarkdownContent({
  content,
  className,
  isStreaming = false,
}: MarkdownContentProps) {
  const { t } = useSkulkTranslation();
  const containerRef = useRef<HTMLDivElement>(null);
  const processed = useMemo(
    () => processMarkdown(content, t, isStreaming),
    [content, t, isStreaming],
  );

  const handleClick = useCallback((e: MouseEvent) => {
    const target = e.target as HTMLElement;
    if (target.classList.contains('mc-copy-btn')) {
      const code = decodeURIComponent(target.getAttribute('data-code') || '');
      void copyToClipboard(code).then(() => {
        const original = target.textContent;
        target.textContent = t('markdown.copied', 'Copied');
        setTimeout(() => { target.textContent = original; }, 2000);
      });
    }
  }, [t]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    el.addEventListener('click', handleClick);
    return () => el.removeEventListener('click', handleClick);
  }, [handleClick]);

  return (
    <Container
      ref={containerRef}
      className={className}
      dangerouslySetInnerHTML={{ __html: processed.html }}
    />
  );
});
