import { useTheme } from 'styled-components';
import type { DeviceModel } from '../../types/topology';
import type { Theme } from '../../theme';

const APPLE_LOGO_PATH =
  'M788.1 340.9c-5.8 4.5-108.2 62.2-108.2 190.5 0 148.4 130.3 200.9 134.2 202.2-.6 3.2-20.7 71.9-68.7 141.9-42.8 61.6-87.5 123.1-155.5 123.1s-85.5-39.5-164-39.5c-76.5 0-103.7 40.8-165.9 40.8s-105.6-57-155.5-127C46.7 790.7 0 663 0 541.8c0-194.4 126.4-297.5 250.8-297.5 66.1 0 121.2 43.4 162.7 43.4 39.5 0 101.1-46 176.3-46 28.5 0 130.9 2.6 198.3 99.2zm-234-181.5c31.1-36.9 53.1-88.1 53.1-139.3 0-7.1-.6-14.3-1.9-20.1-50.6 1.9-110.8 33.7-147.1 75.8-28.5 32.4-55.1 83.6-55.1 135.5 0 7.8 1.3 15.6 1.9 18.1 3.2.6 8.4 1.3 13.6 1.3 45.4 0 102.5-30.4 135.5-71.3z';
const LOGO_NATIVE_WIDTH = 814;
const LOGO_NATIVE_HEIGHT = 1000;

const WINDOWS_LOGO_PATH =
  'M0 0h11v11H0V0zm13 0h11v11H13V0zM0 13h11v11H0V13zm13 0h11v11H13V13z';
const WINDOWS_LOGO_SIZE = 24;

/** Centered Apple mark shared by the Mac glyphs. The desktop Macs fill it
 *  with the device outline colour so the mark always matches the case's
 *  wire in both palettes; the MacBook keeps its white-on-screen fill. Marks
 *  below a legible height render nothing, so miniature glyph contexts (the
 *  cluster card's 48px tiles, drawn with a dimmed wire) stay clean instead
 *  of carrying an unreadable smudge. */
function AppleMark({ cx, centerY, targetH, fill, opacity = 0.85 }: { cx: number; centerY: number; targetH: number; fill: string; opacity?: number }) {
  if (targetH < 12) return null;
  const scale = targetH / LOGO_NATIVE_HEIGHT;
  const x = cx - (LOGO_NATIVE_WIDTH * scale) / 2;
  const y = centerY - targetH / 2;
  return (
    <path d={APPLE_LOGO_PATH} transform={`translate(${x}, ${y}) scale(${scale})`}
      fill={fill} opacity={opacity} />
  );
}

/** Centered four-pane Windows mark shared by Windows PC glyphs. */
function WindowsMark({ cx, centerY, targetH, fill, opacity = 0.85 }: { cx: number; centerY: number; targetH: number; fill: string; opacity?: number }) {
  if (targetH < 10) return null;
  const scale = targetH / WINDOWS_LOGO_SIZE;
  const x = cx - targetH / 2;
  const y = centerY - targetH / 2;
  return (
    <path d={WINDOWS_LOGO_PATH} transform={`translate(${x}, ${y}) scale(${scale})`}
      fill={fill} opacity={opacity} />
  );
}

export interface DeviceIconProps {
  model: DeviceModel;
  /** 0-100 */
  ramPercent: number;
  width: number;
  height: number;
  wireColor?: string;
  strokeWidth?: number;
  fillColor?: string;
  /** unique id prefix for SVG clip paths */
  clipId?: string;
}

export function DeviceIcon({
  model,
  ramPercent,
  width,
  height,
  wireColor: wireColorProp,
  strokeWidth = 1.5,
  fillColor: fillColorProp,
  clipId = 'device',
}: DeviceIconProps) {
  const theme = useTheme() as Theme;
  const wireColor = wireColorProp ?? theme.colors.deviceIconStroke;
  const fillColor = fillColorProp ?? theme.colors.deviceIconFill;
  const bodyColor = theme.colors.deviceBody;
  const ramColor = theme.colors.ramFill;
  const labelColor = theme.colors.deviceLabel;
  const cx = width / 2;
  const cy = height / 2;
  const common = { cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, ramColor };

  if (model === 'mac-studio') return <MacStudio {...common} bodyColor={bodyColor} />;
  if (model === 'mac-mini') return <MacMini {...common} bodyColor={bodyColor} />;
  if (model === 'macbook-pro') return <MacBookPro {...common} bodyColor={bodyColor} />;
  if (model === 'windows-pc') return <WindowsPc {...common} bodyColor={bodyColor} />;
  if (model === 'amd-strix') return <AmdStrix {...common} bodyColor={bodyColor} labelColor={labelColor} />;
  if (model === 'nvidia-gpu') return <NvidiaGpu {...common} bodyColor={bodyColor} />;
  return <HexagonDefault {...common} fillColor={fillColor} />;
}

interface MacStudioProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string;
}

function MacStudio({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor }: MacStudioProps) {
  const boxW = width * 0.82;
  const boxH = height * 0.7;
  const x = cx - boxW / 2;
  const y = cy - boxH / 2;
  const cornerRadius = 4;
  const topSurfaceH = boxH * 0.15;
  const bodyH = boxH - topSurfaceH;
  const memFillH = (ramPercent / 100) * bodyH;
  const slotH = boxH * 0.14;
  const vSlotW = boxW * 0.05;
  const vSlotY = y + topSurfaceH + bodyH * 0.6;

  return (
    <g>
      <defs>
        <clipPath id={`${clipId}-studio`}>
          <rect x={x} y={y + topSurfaceH} width={boxW} height={bodyH} rx={cornerRadius - 1} />
        </clipPath>
      </defs>
      {/* Body */}
      <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {/* RAM fill */}
      {ramPercent > 0 && (
        <rect x={x} y={y + topSurfaceH + (bodyH - memFillH)} width={boxW} height={memFillH}
          fill={ramColor} clipPath={`url(#${clipId}-studio)`} />
      )}
      {/* USB-C slots */}
      {[cx - boxW * 0.28, cx - boxW * 0.18].map((vx, i) => (
        <rect key={i} x={vx - vSlotW / 2} y={vSlotY} width={vSlotW} height={slotH}
          fill="rgba(0,0,0,0.35)" rx={1.5} />
      ))}
      {/* SD card slot */}
      <rect x={cx - boxW * 0.11} y={vSlotY} width={boxW * 0.12} height={slotH * 0.6}
        fill="rgba(0,0,0,0.35)" rx={1} />
      {/* Apple mark, centred in the upper body clear of the port row */}
      <AppleMark cx={cx} centerY={y + topSurfaceH + bodyH * 0.34} targetH={bodyH * 0.4} fill={wireColor} />
    </g>
  );
}

interface MacMiniProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string;
}

function MacMini({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor }: MacMiniProps) {
  const boxW = width * 0.85;
  const boxH = height * 0.58;
  const x = cx - boxW / 2;
  const y = cy - boxH / 2;
  const cornerRadius = 3;
  const topSurfaceH = boxH * 0.2;
  const bodyH = boxH - topSurfaceH;
  const memFillH = (ramPercent / 100) * bodyH;
  const slotH = boxH * 0.2;
  const vSlotW = boxW * 0.045;
  const vSlotY = y + topSurfaceH + bodyH * 0.45;

  return (
    <g>
      <defs>
        <clipPath id={`${clipId}-mini`}>
          <rect x={x} y={y + topSurfaceH} width={boxW} height={bodyH} rx={cornerRadius - 1} />
        </clipPath>
      </defs>
      <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {ramPercent > 0 && (
        <rect x={x} y={y + topSurfaceH + (bodyH - memFillH)} width={boxW} height={memFillH}
          fill={ramColor} clipPath={`url(#${clipId}-mini)`} />
      )}
      {/* Port slots sit well left of centre so they never crowd the Apple
          mark's clear space. */}
      {[cx - boxW * 0.34, cx - boxW * 0.24].map((vx, i) => (
        <rect key={i} x={vx - vSlotW / 2} y={vSlotY} width={vSlotW} height={slotH}
          fill="rgba(0,0,0,0.35)" rx={1.2} />
      ))}
      {/* Apple mark, optically centred on the whole case (measuring from the
          body alone reads low because the top-surface strip adds visual
          height above it) */}
      <AppleMark cx={cx} centerY={y + boxH * 0.47} targetH={bodyH * 0.52} fill={wireColor} />
    </g>
  );
}

interface WindowsPcProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string;
}

function WindowsPc({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor }: WindowsPcProps) {
  const boxW = width * 0.85;
  const boxH = height * 0.58;
  const x = cx - boxW / 2;
  const y = cy - boxH / 2;
  const cornerRadius = 3;
  const memFillH = (ramPercent / 100) * boxH;
  const slotH = boxH * 0.18;
  const vSlotW = boxW * 0.045;
  const vSlotY = y + boxH * 0.41;

  return (
    <g>
      <defs>
        <clipPath id={`${clipId}-windows`}>
          <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius - 1} />
        </clipPath>
      </defs>
      <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {ramPercent > 0 && (
        <rect x={x} y={y + (boxH - memFillH)} width={boxW} height={memFillH}
          fill={ramColor} clipPath={`url(#${clipId}-windows)`} />
      )}
      {[cx - boxW * 0.34, cx - boxW * 0.24].map((vx, i) => (
        <rect key={i} x={vx - vSlotW / 2} y={vSlotY} width={vSlotW} height={slotH}
          fill="rgba(0,0,0,0.35)" rx={1.2} />
      ))}
      <WindowsMark cx={cx} centerY={y + boxH / 2} targetH={boxH * 0.42} fill={wireColor} />
    </g>
  );
}


interface NvidiaGpuProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string;
}

/**
 * NVIDIA Grace/Blackwell mini PC (GB10-class: DGX Spark, ASUS Ascent GX10).
 * Drawn in the same visual language as the other fleet glyphs so the ring
 * reads as one family: a low wide case with the theme body, the RAM fill
 * rising from the bottom, and small feet like the AMD tile. The
 * distinguishing signals are the ribbed front (the GX10's vertical fluting)
 * and the NVIDIA wordmark in brand green. The memory fill represents the
 * unified pool like every other tile.
 */
function NvidiaGpu({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor }: NvidiaGpuProps) {
  const boxW = width * 0.85;
  const boxH = height * 0.55;
  const x = cx - boxW / 2;
  const y = cy - boxH / 2;
  const cornerRadius = 3;
  const memFillH = (ramPercent / 100) * boxH;
  const bodyClip = `${clipId}-nvidia-body`;

  // Ribbed front: dense vertical flutes across the lower case.
  const ribCount = 14;
  const ribPad = boxW * 0.06;
  const ribAreaW = boxW - ribPad * 2;
  const ribGap = ribAreaW / ribCount;
  const ribW = Math.max(1, ribGap * 0.42);
  const ribTop = y + boxH * 0.42;
  const ribH = boxH * 0.5;

  const footW = boxW * 0.08;
  const footH = Math.max(1.5, height * 0.02);
  const footY = y + boxH;

  return (
    <g>
      <defs>
        <clipPath id={bodyClip}>
          <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius - 1} />
        </clipPath>
      </defs>
      {/* Case body */}
      <rect x={x} y={y} width={boxW} height={boxH} rx={cornerRadius}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {/* RAM fill rises from the bottom */}
      {ramPercent > 0 && (
        <rect x={x} y={y + (boxH - memFillH)} width={boxW} height={memFillH}
          fill={ramColor} clipPath={`url(#${bodyClip})`} />
      )}
      {/* Fluted front */}
      {Array.from({ length: ribCount }, (_, i) => (
        <rect key={i} x={x + ribPad + i * ribGap + (ribGap - ribW) / 2} y={ribTop}
          width={ribW} height={ribH} rx={ribW / 2}
          fill="rgba(0,0,0,0.28)" clipPath={`url(#${bodyClip})`} />
      ))}
      {/* NVIDIA wordmark in brand green, centred above the flutes */}
      <text x={cx} y={y + boxH * 0.26} textAnchor="middle" dominantBaseline="central"
        fontFamily="Arial, Helvetica, sans-serif" fontWeight={700}
        fontSize={Math.max(9, boxH * 0.24)} letterSpacing={boxH * 0.02}
        fill="#76B900">NVIDIA</text>
      {/* Feet */}
      {[x + boxW * 0.12, x + boxW * 0.88 - footW].map((fx, i) => (
        <rect key={i} x={fx} y={footY} width={footW} height={footH} rx={footH / 2}
          fill="#8a8f98" />
      ))}
    </g>
  );
}

interface AmdStrixProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string; labelColor: string;
}

/**
 * AMD Ryzen AI Max (Strix Halo) mini-PC. Rendered in the same visual language as
 * the Mac glyphs (theme device body, RAM fills from the bottom in the theme
 * accent) so the fleet reads as one family; the distinguishing signal is the
 * AMD wordmark plus the wider, low-profile box on a silver base. The wordmark
 * uses a theme-aware label colour (slate-grey in light mode, white in dark) so it
 * stays readable over both the empty case and the RAM fill.
 */
function AmdStrix({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor, labelColor }: AmdStrixProps) {
  const boxW = width * 0.88;
  const bodyH = height * 0.44;
  const baseH = height * 0.09;
  const totalH = bodyH + baseH;
  const x = cx - boxW / 2;
  const y = cy - totalH / 2;
  const cornerRadius = 3;
  const memFillH = (ramPercent / 100) * bodyH;

  const baseY = y + bodyH;
  const baseW = boxW * 1.04;
  const baseX = cx - baseW / 2;
  const footW = boxW * 0.08;
  const footH = Math.max(1.5, height * 0.02);
  const footY = baseY + baseH;

  const bodyClip = `${clipId}-amd-body`;

  return (
    <g>
      <defs>
        <clipPath id={bodyClip}>
          <rect x={x} y={y} width={boxW} height={bodyH} rx={cornerRadius} />
        </clipPath>
      </defs>

      {/* Case body (theme colour, like the Mac glyphs) */}
      <rect x={x} y={y} width={boxW} height={bodyH} rx={cornerRadius}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {/* RAM fill rises from the bottom */}
      {ramPercent > 0 && (
        <rect x={x} y={y + (bodyH - memFillH)} width={boxW} height={memFillH}
          fill={ramColor} clipPath={`url(#${bodyClip})`} />
      )}
      {/* AMD wordmark (theme-aware label colour) */}
      <text x={cx} y={y + bodyH / 2} textAnchor="middle" dominantBaseline="central"
        fontFamily="Arial, Helvetica, sans-serif" fontWeight={700}
        fontSize={bodyH * 0.42} letterSpacing={bodyH * 0.03}
        fill={labelColor}>AMD</text>

      {/* Silver base + feet (the low-profile box silhouette) */}
      <rect x={baseX} y={baseY} width={baseW} height={baseH} rx={2}
        fill="#c3c7cf" stroke={wireColor} strokeWidth={strokeWidth * 0.6} />
      {[baseX + baseW * 0.12, baseX + baseW * 0.88 - footW].map((fx, i) => (
        <rect key={i} x={fx} y={footY} width={footW} height={footH} rx={footH / 2}
          fill="#8a8f98" />
      ))}
    </g>
  );
}

interface MacBookProProps {
  cx: number; cy: number; width: number; height: number;
  ramPercent: number; wireColor: string; strokeWidth: number; clipId: string;
  bodyColor: string; ramColor: string;
}

function MacBookPro({ cx, cy, width, height, ramPercent, wireColor, strokeWidth, clipId, bodyColor, ramColor }: MacBookProProps) {
  const screenW = width * 0.72;
  const screenH = height * 0.62;
  const baseH = height * 0.26;
  const screenX = cx - screenW / 2;
  const screenY = cy - (screenH + baseH) / 2;
  const bezel = 3;
  const innerW = screenW - bezel * 2;
  const innerH = screenH - bezel * 2;
  const memFillH = (ramPercent / 100) * innerH;


  // Base (keyboard) trapezoid
  const baseY = screenY + screenH;
  const baseTopW = screenW;
  const baseBottomW = width * 0.85;
  const baseTopX = cx - baseTopW / 2;
  const baseBottomX = cx - baseBottomW / 2;

  const keyboardX = baseTopX + 6;
  const keyboardY = baseY + 3;
  const keyboardW = baseTopW - 12;
  const keyboardH = baseH * 0.55;

  const trackpadW = baseTopW * 0.4;
  const trackpadX = cx - trackpadW / 2;
  const trackpadY = baseY + keyboardH + 5;
  const trackpadH = baseH * 0.3;

  return (
    <g>
      <defs>
        <clipPath id={`${clipId}-mbp-screen`}>
          <rect x={screenX + bezel} y={screenY + bezel} width={innerW} height={innerH} rx={2} />
        </clipPath>
      </defs>
      {/* Screen frame */}
      <rect x={screenX} y={screenY} width={screenW} height={screenH} rx={3}
        fill={bodyColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {/* Screen inner */}
      <rect x={screenX + bezel} y={screenY + bezel} width={innerW} height={innerH} rx={2}
        fill={bodyColor} />
      {/* RAM fill on screen */}
      {ramPercent > 0 && (
        <rect x={screenX + bezel} y={screenY + bezel + (innerH - memFillH)} width={innerW} height={memFillH}
          fill={ramColor} clipPath={`url(#${clipId}-mbp-screen)`} />
      )}
      {/* Apple logo */}
      <AppleMark cx={cx} centerY={screenY + screenH / 2} targetH={screenH * 0.22} fill="#FFFFFF" opacity={0.9} />
      {/* Keyboard base */}
      <path
        d={`M ${baseTopX} ${baseY} L ${baseTopX + baseTopW} ${baseY} L ${baseBottomX + baseBottomW} ${baseY + baseH} L ${baseBottomX} ${baseY + baseH} Z`}
        fill="#2c2c2c" stroke={wireColor} strokeWidth={1} />
      {/* Keyboard area */}
      <rect x={keyboardX} y={keyboardY} width={keyboardW} height={keyboardH}
        fill="rgba(0,0,0,0.2)" rx={2} />
      {/* Trackpad */}
      <rect x={trackpadX} y={trackpadY} width={trackpadW} height={trackpadH}
        fill="rgba(255,255,255,0.08)" rx={2} />
    </g>
  );
}

interface HexagonDefaultProps {
  cx: number; cy: number; width: number; height: number;
  wireColor: string; strokeWidth: number; fillColor: string;
  ramPercent: number; clipId: string;
  ramColor: string;
}

function HexagonDefault({ cx, cy, width, height, wireColor, strokeWidth, fillColor, ramPercent, clipId, ramColor }: HexagonDefaultProps) {
  const hexRadius = Math.min(width, height) * 0.42;
  const points = Array.from({ length: 6 }, (_, i) => {
    const angle = ((i * 60 - 30) * Math.PI) / 180;
    return `${cx + hexRadius * Math.cos(angle)},${cy + hexRadius * Math.sin(angle)}`;
  }).join(' ');

  // Bounding box of the hexagon for RAM fill clipping
  const hexTop = cy - hexRadius;
  const hexH = hexRadius * 2;
  const hexLeft = cx - hexRadius;
  const hexW = hexRadius * 2;
  const memFillH = (ramPercent / 100) * hexH;

  return (
    <g>
      <defs>
        <clipPath id={`${clipId}-hex`}>
          <polygon points={points} />
        </clipPath>
      </defs>
      <polygon points={points} fill={fillColor} stroke={wireColor} strokeWidth={strokeWidth} />
      {ramPercent > 0 && (
        <rect x={hexLeft} y={hexTop + (hexH - memFillH)} width={hexW} height={memFillH}
          fill={ramColor} clipPath={`url(#${clipId}-hex)`} />
      )}
    </g>
  );
}
