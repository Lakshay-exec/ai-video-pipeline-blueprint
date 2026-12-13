import React from 'react';
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';

export const ChapterCard = ({ chapterNum, title, subtitle, accent = '#00E676' }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 120 } });
  const fadeOut = interpolate(frame, [durationInFrames - 12, durationInFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const lineWidth = interpolate(enter, [0, 1], [0, 220]);
  const translateY = interpolate(enter, [0, 1], [35, 0]);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#050608',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: 'Inter, Helvetica, Arial, sans-serif',
        opacity: fadeOut,
      }}
    >
      <div style={{ textAlign: 'center', transform: `translateY(${translateY}px)`, opacity: enter }}>
        <div style={{ color: accent, fontSize: 30, fontWeight: 700, letterSpacing: 10, marginBottom: 18 }}>
          PART {chapterNum}
        </div>
        <div style={{ color: '#FFFFFF', fontSize: 82, fontWeight: 900, letterSpacing: 2, maxWidth: 1400, lineHeight: 1.08 }}>
          {String(title || '').toUpperCase()}
        </div>
        <div
          style={{
            height: 4,
            width: lineWidth,
            backgroundColor: accent,
            margin: '28px auto',
            borderRadius: 2,
          }}
        />
        {subtitle ? (
          <div style={{ color: '#A0A8B0', fontSize: 32, fontWeight: 400, letterSpacing: 1 }}>
            {subtitle}
          </div>
        ) : null}
      </div>
    </AbsoluteFill>
  );
};

export const KineticOverlay = ({ headline, accentWord, accent = '#00E676' }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const pop = spring({ frame, fps, config: { damping: 14, stiffness: 150 } });
  const exit = interpolate(frame, [durationInFrames - 10, durationInFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const scale = interpolate(pop, [0, 1], [0.92, 1]);
  const words = String(headline || '').toUpperCase().split(/\s+/).filter(Boolean);
  const target = String(accentWord || '').toUpperCase();

  return (
    <AbsoluteFill
      style={{
        backgroundColor: 'transparent',
        justifyContent: 'flex-end',
        alignItems: 'center',
        paddingBottom: 115,
        fontFamily: 'Inter, Helvetica, Arial, sans-serif',
      }}
    >
      <div
        style={{
          backgroundColor: 'rgba(8, 10, 14, 0.84)',
          borderLeft: `6px solid ${accent}`,
          padding: '22px 42px',
          borderRadius: 8,
          transform: `scale(${scale})`,
          opacity: pop * exit,
          boxShadow: '0 20px 50px rgba(0,0,0,0.65)',
        }}
      >
        <div style={{ fontSize: 52, fontWeight: 800, letterSpacing: 2, display: 'flex', gap: 16 }}>
          {words.map((w, i) => (
            <span key={i} style={{ color: target && w.includes(target) ? accent : '#FFFFFF' }}>
              {w}
            </span>
          ))}
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const PrincipleCard = ({ label, title, body, accent = '#00E676' }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({ frame, fps, config: { damping: 16, stiffness: 110 } });
  const barProgress = interpolate(frame, [10, durationInFrames - 15], [0, 100], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const fadeOut = interpolate(frame, [durationInFrames - 10, durationInFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#07090D',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: 'Inter, Helvetica, Arial, sans-serif',
        opacity: fadeOut,
      }}
    >
      <div
        style={{
          width: 1320,
          padding: '70px 80px',
          backgroundColor: '#0D1117',
          border: '1px solid rgba(255,255,255,0.08)',
          borderRadius: 16,
          transform: `translateY(${interpolate(enter, [0, 1], [30, 0])}px)`,
          opacity: enter,
          boxShadow: '0 30px 90px rgba(0,0,0,0.75)',
        }}
      >
        <div style={{ color: accent, fontSize: 24, fontWeight: 700, letterSpacing: 6, marginBottom: 20 }}>
          {String(label || 'KEY FRAMEWORK').toUpperCase()}
        </div>
        <div style={{ color: '#FFFFFF', fontSize: 64, fontWeight: 900, lineHeight: 1.12, marginBottom: 26 }}>
          {String(title || '').toUpperCase()}
        </div>
        <div style={{ color: '#C9D1D9', fontSize: 34, lineHeight: 1.45, fontWeight: 400, marginBottom: 44 }}>
          {body}
        </div>
        <div style={{ width: '100%', height: 6, backgroundColor: 'rgba(255,255,255,0.1)', borderRadius: 3 }}>
          <div style={{ width: `${barProgress}%`, height: '100%', backgroundColor: accent, borderRadius: 3 }} />
        </div>
      </div>
    </AbsoluteFill>
  );
};
