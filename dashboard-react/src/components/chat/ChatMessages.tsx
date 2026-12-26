import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { copyToClipboard } from '../../utils/clipboard';
import styled, { css, keyframes, useTheme } from 'styled-components';
import { FiChevronDown, FiVolume2, FiVolumeX } from 'react-icons/fi';
import type { Theme } from '../../theme';
import type { ChatMessage } from '../../types/chat';
import { getFileIcon } from '../../types/chat';
import { MarkdownContent } from '../display/MarkdownContent';
import { TokenHeatmap } from '../display/TokenHeatmap';
import { PrefillProgressBar, type PrefillProgress } from '../display/PrefillProgressBar';
import { ImageLightbox } from '../display/ImageLightbox';
import { Button } from '../common/Button';
import { useSkulkTranslation } from '../../i18n/tolgee';

export interface ChatMessagesProps {
  messages: ChatMessage[];
  /** Current streaming response text, or null if not streaming. */
  streamingContent?: string | null;
  /** Current streaming thinking text, or null if not streaming thinking. */
  streamingThinking?: string | null;
  isLoading?: boolean;
  prefillProgress?: PrefillProgress | null;
  onDelete?: (messageId: string) => void;
  onEdit?: (messageId: string, content: string) => void;
  onRegenerate?: () => void;
  onContinue?: () => void;
  onRegenerateFromToken?: (tokenIndex: number) => void;
  /** Whether assistant messages can be sent to a mounted TTS model. */
  isSpeechPlaybackAvailable?: boolean;
  /** Message id currently being spoken, if any. */
  speakingMessageId?: string | null;
  /** Speak an assistant message through the selected TTS model. */
  onSpeakMessage?: (messageId: string, content: string) => void;
  /** Stop dashboard-managed speech playback. */
  onStopSpeaking?: () => void;
  /** Externally controlled expanded thinking message IDs */
  expandedThinkingIds?: Set<string>;
  onToggleThinking?: (messageId: string) => void;
  className?: string;
}

/* ---- helpers ---- */

function formatTime(ts: number): string {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

/* ---- animations ---- */

const blink = keyframes`
  0%, 100% { opacity: 1; }
  50%      { opacity: 0; }
`;

/* ---- styles ---- */

const Container = styled.div`
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 16px 24px;
  position: relative;
`;

const EmptyState = styled.div`
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 80px 0;
  gap: 16px;
  color: ${({ theme }) => theme.colors.textSecondary};
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.md};
  letter-spacing: 1px;
`;

const Circle = styled.div<{ $size: number; $opacity: number }>`
  position: absolute;
  width: ${({ $size }) => $size}px;
  height: ${({ $size }) => $size}px;
  border-radius: 50%;
  border: 1.5px solid ${({ theme }) => theme.colors.gold};
  box-shadow: 0 0 8px ${({ theme }) => theme.colors.gold};
  opacity: ${({ $opacity }) => $opacity};
`;

const MessageCard = styled.div<{ $role: 'user' | 'assistant' }>`
  min-width: 0; position: relative;
  align-self: ${({ $role }) => $role === 'user' ? 'flex-end' : 'flex-start'};
  max-width: ${({ $role }) => $role === 'user' ? '86%' : '96%'};
`;

const MsgHeader = styled.div`
  flex-wrap: wrap;
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
  font-size: 10.5px;
  font-family: ${({ theme }) => theme.fonts.mono};
`;

const RoleLabel = styled.span<{ $role: 'user' | 'assistant' }>`
  color: ${({ $role, theme }) => ($role === 'assistant' ? theme.colors.accentText : theme.colors.textSecondary)};
  font-weight: 600;
  font-size: 10px; letter-spacing: .12em; text-transform: uppercase;
`;

const Timestamp = styled.span`
  color: ${({ theme }) => theme.colors.subtleText};
`;

const StatLabel = styled.span`
  color: ${({ theme }) => theme.colors.subtleText};
  font-variant-numeric: tabular-nums;
  & > span { color: ${({ theme }) => theme.colors.accentText}; }
`;

const Dot = styled.span<{ $color: string }>`
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: ${({ $color }) => $color};
`;

const Spacer = styled.span`flex: 1;`;

const UserContent = styled.div`
  background: ${({ theme }) => theme.colors.selected};
  border: 1px solid ${({ theme }) => theme.colors.border};
  border-radius: 12px 12px 4px 12px; padding: 10px 14px;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: 14px;
  white-space: pre-wrap;
  line-height: 1.5;
  color: ${({ theme }) => theme.colors.text};
`;

const Cursor = styled.span`
  display: inline-block;
  width: 8px;
  height: 16px;
  background: ${({ theme }) => theme.colors.gold};
  margin-left: 2px;
  vertical-align: text-bottom;
  animation: ${blink} 0.8s step-end infinite;
`;

const Actions = styled.div`
  display: flex;
  gap: 4px;
  margin-top: 8px;
  opacity: 0;
  transition: opacity 0.15s;
  ${MessageCard}:hover &, ${MessageCard}:focus-within & { opacity: 1; }
  @media (hover: none) { opacity: 1; }
`;

const ActiveGhostBtn = styled(Button)<{ $active?: boolean }>`
  ${({ $active }) =>
    $active &&
    css`
      color: ${({ theme }) => theme.colors.accentText};
      background: ${({ theme }) => theme.colors.goldBg};
    `}
`;

const EditArea = styled.textarea`
  all: unset;
  width: 100%;
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.md};
  color: ${({ theme }) => theme.colors.text};
  background: ${({ theme }) => theme.colors.bg};
  border: 1px solid ${({ theme }) => theme.colors.goldDim};
  border-radius: ${({ theme }) => theme.radii.sm};
  padding: 8px;
  resize: none;
  min-height: 40px;
  max-height: 200px;
  box-sizing: border-box;
`;

const BtnRow = styled.div`
  display: flex;
  gap: 6px;
  margin-top: 6px;
`;


const ConfirmBox = styled.div`
  padding: 8px;
  margin-top: 8px;
  border: 1px solid ${({ theme }) => theme.colors.errorBg};
  border-radius: ${({ theme }) => theme.radii.sm};
  font-size: ${({ theme }) => theme.fontSizes.label};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.errorText};
`;


const ThinkingBlock = styled.div<{ $open: boolean }>`
  margin: 8px 0;
  border: 1px solid ${({ theme }) => theme.colors.goldBg};
  border-radius: ${({ theme }) => theme.radii.md};
  overflow: hidden;
`;

const ThinkingHeader = styled.button`
  all: unset;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 6px;
  width: 100%;
  padding: 6px 10px;
  font-size: ${({ theme }) => theme.fontSizes.label};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.accentText};
  transition: background 0.15s;
  box-sizing: border-box;
  &:hover { background: ${({ theme }) => theme.colors.goldBg}; }
`;

const ThinkingChevron = styled.span<{ $open: boolean }>`
  transition: transform 0.15s;
  ${({ $open }) => $open && css`transform: rotate(90deg);`}
`;

const ThinkingContent = styled.div`
  padding: 8px 10px;
  font-size: ${({ theme }) => theme.fontSizes.tableBody};
  color: ${({ theme }) => theme.colors.subtleText};
  border-top: 1px solid ${({ theme }) => theme.colors.goldBg};

  & * {
    color: inherit;
  }
`;

const ShowHideBtn = styled.span`
  cursor: pointer;
  font-size: ${({ theme }) => theme.fontSizes.xs};
  font-family: ${({ theme }) => theme.fonts.body};
  color: ${({ theme }) => theme.colors.subtleText};
  text-transform: uppercase;
  letter-spacing: 0.5px;
  transition: color 0.15s;
  &:hover { color: ${({ theme }) => theme.colors.text}; }
`;

const StreamThinkingBody = styled.div`
  max-height: 400px;
  overflow-y: auto;
`;

const ImageGrid = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0;
`;

const GenImage = styled.img`
  max-width: 256px;
  max-height: 256px;
  border-radius: ${({ theme }) => theme.radii.md};
  cursor: pointer;
  border: 1px solid ${({ theme }) => theme.colors.border};
  transition: border-color 0.15s;
  &:hover { border-color: ${({ theme }) => theme.colors.goldDim}; }
`;

const AttachmentRow = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 8px;
`;

const AttachThumb = styled.img`
  width: 48px;
  height: 48px;
  object-fit: cover;
  border-radius: ${({ theme }) => theme.radii.sm};
  cursor: pointer;
  border: 1px solid ${({ theme }) => theme.colors.goldDim};
`;

const AttachFile = styled.span`
  font-size: ${({ theme }) => theme.fontSizes.sm};
  color: ${({ theme }) => theme.colors.subtleText};
`;

const ErrorNotice = styled.div`
  margin-top: 10px;
  padding: 6px 10px;
  border-radius: ${({ theme }) => theme.radii.sm};
  background: ${({ theme }) => theme.colors.errorBg};
  color: ${({ theme }) => theme.colors.errorText};
  font-family: ${({ theme }) => theme.fonts.body};
  font-size: ${({ theme }) => theme.fontSizes.sm};
  white-space: pre-wrap;
  overflow-wrap: anywhere;
`;

const TruncationNotice = styled.div`
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 10px;
  padding: 6px 10px;
  border-radius: ${({ theme }) => theme.radii.sm};
  border: 1px solid ${({ theme }) => theme.colors.goldDim};
  background: ${({ theme }) => theme.colors.goldBg};
  color: ${({ theme }) => theme.colors.accentText};
  font-family: ${({ theme }) => theme.fonts.mono};
  font-size: ${({ theme }) => theme.fontSizes.label};
`;

const ScrollBtn = styled.button`
  all: unset;
  cursor: pointer;
  position: sticky;
  bottom: 16px;
  align-self: center;
  /* Above message cards, below the mobile panel drawers (z 5) and their backdrop (z 4). */
  z-index: 3;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: ${({ theme }) => theme.colors.surface};
  border: 1px solid ${({ theme }) => theme.colors.goldDim};
  color: ${({ theme }) => theme.colors.accentText};
  box-shadow: 0 4px 12px ${({ theme }) => theme.colors.shadow};
  transition: all 0.15s;

  &:hover {
    background: ${({ theme }) => theme.colors.goldBg};
    border-color: ${({ theme }) => theme.colors.goldDim};
  }
`;

/* ---- component ---- */

export function ChatMessages({
  messages,
  streamingContent,
  streamingThinking,
  isLoading = false,
  prefillProgress,
  onDelete,
  onEdit,
  onRegenerate,
  onContinue,
  onRegenerateFromToken,
  isSpeechPlaybackAvailable = false,
  speakingMessageId = null,
  onSpeakMessage,
  onStopSpeaking,
  expandedThinkingIds: externalExpanded,
  onToggleThinking: externalToggle,
  className,
}: ChatMessagesProps) {
  const { t } = useSkulkTranslation();
  const containerRef = useRef<HTMLDivElement>(null);
  const pinnedToBottomRef = useRef(true);
  const [showScrollBtn, setShowScrollBtn] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editContent, setEditContent] = useState('');
  const [deleteConfirmId, setDeleteConfirmId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [internalExpanded, setInternalExpanded] = useState<Set<string>>(new Set());
  const expandedThinking = externalExpanded ?? internalExpanded;
  const [heatmapVisible, setHeatmapVisible] = useState<Set<string>>(new Set());
  const [lightboxSrc, setLightboxSrc] = useState<string | null>(null);
  const [streamThinkingOpen, setStreamThinkingOpen] = useState(false);
  const lastCountRef = useRef(messages.length);
  const theme = useTheme() as Theme;

  const getScrollParent = useCallback(
    () => containerRef.current?.parentElement ?? null,
    [],
  );

  const updateScrollState = useCallback(() => {
    const parent = getScrollParent();
    if (!parent) return;
    const dist = parent.scrollHeight - parent.scrollTop - parent.clientHeight;
    const pinnedToBottom = dist <= 100;
    pinnedToBottomRef.current = pinnedToBottom;
    setShowScrollBtn(!pinnedToBottom);
  }, [getScrollParent]);

  const scrollToBottom = useCallback(
    (behavior: ScrollBehavior = 'smooth') => {
      const parent = getScrollParent();
      if (!parent) return;
      parent.scrollTo({ top: parent.scrollHeight, behavior });
      pinnedToBottomRef.current = true;
      setShowScrollBtn(false);
    },
    [getScrollParent],
  );

  // Reset streaming thinking toggle when new stream starts
  const prevStreamingThinking = useRef(streamingThinking);
  useEffect(() => {
    if (streamingThinking && !prevStreamingThinking.current) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- A new external stream resets the disclosure without changing persisted message state.
      setStreamThinkingOpen(false);
    }
    prevStreamingThinking.current = streamingThinking;
  }, [streamingThinking]);

  // Auto-scroll on new messages
  useEffect(() => {
    if (messages.length > lastCountRef.current) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- Synchronize DOM scrolling after the message list has committed.
      scrollToBottom();
    }
    lastCountRef.current = messages.length;
  }, [messages.length, scrollToBottom]);

  // Keep the viewport pinned while a streamed assistant response grows.
  useEffect(() => {
    if (
      !pinnedToBottomRef.current
      || (streamingContent == null && !streamingThinking)
    ) {
      return;
    }

    const animationFrameId = requestAnimationFrame(() => {
      scrollToBottom('auto');
    });

    return () => cancelAnimationFrame(animationFrameId);
  }, [streamingContent, streamingThinking, scrollToBottom]);

  // Scroll button visibility
  useEffect(() => {
    const parent = getScrollParent();
    if (!parent) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- Read the committed scroll container when subscribing to its external scroll events.
    updateScrollState();
    parent.addEventListener('scroll', updateScrollState, { passive: true });
    return () => parent.removeEventListener('scroll', updateScrollState);
  }, [getScrollParent, updateScrollState]);

  const copyMessage = useCallback((id: string, content: string) => {
    void copyToClipboard(content);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  }, []);

  const saveEdit = useCallback(() => {
    if (editingId && editContent.trim() && onEdit) {
      onEdit(editingId, editContent.trim());
    }
    setEditingId(null);
  }, [editingId, editContent, onEdit]);

  const toggleThinking = useCallback((id: string) => {
    if (externalToggle) {
      externalToggle(id);
    } else {
      setInternalExpanded((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id); else next.add(id);
        return next;
      });
    }
  }, [externalToggle]);

  const toggleHeatmap = useCallback((id: string) => {
    setHeatmapVisible((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  }, []);

  const renderedHistory = useMemo(() => {
    const lastAssistantIdx = messages.reduce(
      (last, m, idx) => (m.role === 'assistant' ? idx : last),
      -1,
    );
    return messages.map((msg, i) => {
      const isLast = i === lastAssistantIdx;
      return (
        <MessageCard
          key={msg.id}
          $role={msg.role}
          data-message-role={msg.role}
          aria-label={msg.role === 'assistant'
            ? t('chat.messages.assistantMessage', 'Assistant message')
            : t('chat.messages.userMessage', 'User message')}
        >
          {/* Header */}
          <MsgHeader>
            {msg.role === 'assistant' ? (
              <>
                <Dot $color={theme.colors.gold} />
                <RoleLabel $role="assistant">{t('chat.messages.assistantRole', 'Skulk')}</RoleLabel>
                <Timestamp>{formatTime(msg.timestamp)}</Timestamp>
                {msg.ttftMs != null && (
                  <StatLabel>
                    {t('chat.messages.ttftLabel', 'TTFT')} <span>{Math.round(msg.ttftMs)}{t('chat.messages.milliseconds', 'ms')}</span>
                  </StatLabel>
                )}
                {msg.tps != null && (
                  <StatLabel>{t('chat.messages.tpsLabel', 'TPS')} <span>{msg.tps.toFixed(1)}</span></StatLabel>
                )}
              </>
            ) : (
              <>
                <Timestamp>{formatTime(msg.timestamp)}</Timestamp>
                <Spacer />
                <RoleLabel $role="user">{t('chat.messages.userRole', 'Query')}</RoleLabel>
                <Dot $color={theme.colors.textSecondary} />
              </>
            )}
          </MsgHeader>

          {/* Edit mode */}
          {editingId === msg.id ? (
            <div>
              <EditArea
                value={editContent}
                onChange={(e) => setEditContent(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); saveEdit(); } if (e.key === 'Escape') setEditingId(null); }}
                autoFocus
              />
              <BtnRow>
                <Button variant="primary" size="sm" onClick={saveEdit}>{t('common.save', 'Save')}</Button>
                <Button variant="outline" size="sm" onClick={() => setEditingId(null)}>{t('common.cancel', 'Cancel')}</Button>
              </BtnRow>
            </div>
          ) : deleteConfirmId === msg.id ? (
            <ConfirmBox>
              {t('chat.messages.deleteConfirm', 'Delete this message?')}
              <BtnRow>
                <Button variant="danger" size="sm" onClick={() => { onDelete?.(msg.id); setDeleteConfirmId(null); }}>
                  {t('common.delete', 'Delete')}
                </Button>
                <Button variant="outline" size="sm" onClick={() => setDeleteConfirmId(null)}>
                  {t('common.cancel', 'Cancel')}
                </Button>
              </BtnRow>
            </ConfirmBox>
          ) : (
            <>
              {/* Attachments (user messages) */}
              {msg.attachments && msg.attachments.length > 0 && (
                <AttachmentRow>
                  {msg.attachments.map((att) =>
                    att.preview ? (
                      <AttachThumb key={att.id} src={att.preview} alt={att.name} onClick={() => setLightboxSrc(att.preview!)} />
                    ) : (
                      <AttachFile key={att.id}>{getFileIcon(att.type, att.name)} {att.name}</AttachFile>
                    ),
                  )}
                </AttachmentRow>
              )}

              {/* Thinking block */}
              {msg.thinkingContent && (
                <ThinkingBlock $open={expandedThinking.has(msg.id)}>
                  <ThinkingHeader onClick={() => toggleThinking(msg.id)}>
                    <ThinkingChevron $open={expandedThinking.has(msg.id)}>▶</ThinkingChevron>
                    {t('chat.messages.thinking', 'Thinking')}
                    <Spacer />
                    <ShowHideBtn onClick={(e) => { e.stopPropagation(); toggleThinking(msg.id); }}>
                      {expandedThinking.has(msg.id)
                        ? t('common.hide', 'Hide')
                        : t('common.show', 'Show')}
                    </ShowHideBtn>
                  </ThinkingHeader>
                  {expandedThinking.has(msg.id) && (
                    <ThinkingContent><MarkdownContent content={msg.thinkingContent} /></ThinkingContent>
                  )}
                </ThinkingBlock>
              )}

              {/* Prefill progress */}
              {isLoading && isLast && !msg.content && prefillProgress && (
                <PrefillProgressBar progress={prefillProgress} />
              )}

              {/* Generated images */}
              {msg.generatedImages && msg.generatedImages.length > 0 && (
                <ImageGrid>
                  {msg.generatedImages.map((src, j) => (
                    <GenImage
                      key={j}
                      src={src}
                      alt={t('chat.messages.generatedImageAlt', 'Generated {index}', { index: j + 1 })}
                      onClick={() => setLightboxSrc(src)}
                    />
                  ))}
                </ImageGrid>
              )}

              {/* Content */}
              {msg.role === 'assistant' ? (
                <div data-testid="assistant-response-content">
                  {msg.content && <MarkdownContent content={msg.content} />}
                  {isLoading && isLast && <Cursor />}
                  {msg.finishReason === 'length' && (
                    <TruncationNotice role="status" data-testid="output-length-limit-notice">
                      <span>{t('chat.messages.lengthLimitReached', 'Output stopped at the token limit.')}</span>
                      {isLast && !isLoading && onContinue && (
                        <Button variant="outline" size="sm" onClick={onContinue}>
                          {t('chat.messages.continue', 'Continue')}
                        </Button>
                      )}
                    </TruncationNotice>
                  )}
                  {msg.errorMessage && <ErrorNotice role="status" data-testid="reply-error">{msg.errorMessage}</ErrorNotice>}
                </div>
              ) : (
                <UserContent>{msg.content}</UserContent>
              )}

              {/* Token heatmap */}
              {heatmapVisible.has(msg.id) && msg.tokens && (
                <TokenHeatmap
                  tokens={msg.tokens}
                  isGenerating={isLoading}
                  onRegenerateFrom={onRegenerateFromToken}
                />
              )}

              {/* Action buttons */}
              <Actions>
                <Button variant="ghost" size="sm" onClick={() => copyMessage(msg.id, msg.content || msg.errorMessage || '')}>
                  {copiedId === msg.id ? '✓' : t('common.copy', 'Copy')}
                </Button>
                {msg.role === 'assistant' && msg.tokens && (
                  <ActiveGhostBtn
                    variant="ghost"
                    size="sm"
                    $active={heatmapVisible.has(msg.id)}
                    onClick={() => toggleHeatmap(msg.id)}
                  >
                    {t('chat.messages.heatmap', 'Heatmap')}
                  </ActiveGhostBtn>
                )}
                {msg.role === 'assistant' && msg.content && isSpeechPlaybackAvailable && onSpeakMessage && (
                  speakingMessageId === msg.id ? (
                    <ActiveGhostBtn
                      variant="ghost"
                      size="sm"
                      icon
                      $active
                      onClick={onStopSpeaking}
                      aria-label={t('chat.messages.stopSpeech', 'Stop speech')}
                      title={t('chat.messages.stopSpeech', 'Stop speech')}
                    >
                      <FiVolumeX size={15} />
                    </ActiveGhostBtn>
                  ) : (
                    <Button
                      variant="ghost"
                      size="sm"
                      icon
                      onClick={() => onSpeakMessage(msg.id, msg.content)}
                      aria-label={t('chat.messages.speakMessage', 'Speak message')}
                      title={t('chat.messages.speakMessage', 'Speak message')}
                    >
                      <FiVolume2 size={15} />
                    </Button>
                  )
                )}
                {msg.role === 'user' && onEdit && (
                  <Button variant="ghost" size="sm" onClick={() => { setEditingId(msg.id); setEditContent(msg.content); }}>
                    {t('common.edit', 'Edit')}
                  </Button>
                )}
                {msg.role === 'assistant' && isLast && !isLoading && onRegenerate && (
                  <Button variant="ghost" size="sm" onClick={onRegenerate}>
                    {t('chat.messages.regenerate', 'Regenerate')}
                  </Button>
                )}
                {onDelete && (
                  <Button variant="danger" size="sm" onClick={() => setDeleteConfirmId(msg.id)}>
                    {t('common.delete', 'Delete')}
                  </Button>
                )}
              </Actions>
            </>
          )}
        </MessageCard>
      );
    });
  }, [
    messages,
    theme.colors.gold,
    theme.colors.textSecondary,
    editingId,
    editContent,
    deleteConfirmId,
    expandedThinking,
    isLoading,
    prefillProgress,
    heatmapVisible,
    copiedId,
    isSpeechPlaybackAvailable,
    speakingMessageId,
    onDelete,
    onEdit,
    onRegenerate,
    onContinue,
    onRegenerateFromToken,
    onSpeakMessage,
    onStopSpeaking,
    copyMessage,
    saveEdit,
    toggleThinking,
    toggleHeatmap,
    t,
  ]);

  if (messages.length === 0 && !streamingContent && !streamingThinking) {
    return (
      <Container ref={containerRef} className={className}>
        <EmptyState>
          <div style={{ position: 'relative', width: 80, height: 80 }}>
            <Circle $size={80} $opacity={0.35} />
            <Circle $size={56} $opacity={0.25} style={{ top: 12, left: 12 }} />
            <Circle $size={32} $opacity={0.18} style={{ top: 24, left: 24 }} />
          </div>
          {t('chat.messages.empty', 'Awaiting Input')}
        </EmptyState>
      </Container>
    );
  }

  return (
    <Container ref={containerRef} className={className}>
      {renderedHistory}

      {/* Streaming response (not yet a full message) */}
      {(streamingContent != null || streamingThinking) && (
        <MessageCard
          $role="assistant"
          data-message-role="assistant"
          aria-label={t('chat.messages.assistantMessage', 'Assistant message')}
        >
          <MsgHeader>
            <Dot $color={theme.colors.gold} />
            <RoleLabel $role="assistant">{t('chat.messages.assistantRole', 'Skulk')}</RoleLabel>
          </MsgHeader>
          {streamingThinking && (
            <ThinkingBlock $open={streamThinkingOpen}>
              <ThinkingHeader onClick={() => setStreamThinkingOpen((v) => !v)}>
                <ThinkingChevron $open={streamThinkingOpen}>▶</ThinkingChevron>
                {t('chat.messages.thinkingStreaming', 'Thinking...')} ({streamingThinking.length.toLocaleString()} chars)
                <Spacer />
                <ShowHideBtn onClick={(e) => { e.stopPropagation(); setStreamThinkingOpen((v) => !v); }}>
                  {streamThinkingOpen ? t('common.hide', 'Hide') : t('common.show', 'Show')}
                </ShowHideBtn>
              </ThinkingHeader>
              {streamThinkingOpen && (
                <StreamThinkingBody>
                  <ThinkingContent><MarkdownContent content={streamingThinking} isStreaming /></ThinkingContent>
                </StreamThinkingBody>
              )}
            </ThinkingBlock>
          )}
          {streamingContent ? (
            <div data-testid="streaming-assistant-response-content">
              <MarkdownContent content={streamingContent} isStreaming />
              <Cursor />
            </div>
          ) : (
            <Cursor />
          )}
        </MessageCard>
      )}

      {showScrollBtn && (
        <ScrollBtn onClick={() => scrollToBottom()} aria-label={t('chat.messages.scrollToBottom', 'Scroll to bottom')}>
          <FiChevronDown size={16} />
        </ScrollBtn>
      )}

      <ImageLightbox src={lightboxSrc} onClose={() => setLightboxSrc(null)} />
    </Container>
  );
}
