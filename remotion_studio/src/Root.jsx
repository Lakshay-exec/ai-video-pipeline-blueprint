import React from 'react';
import { Composition } from 'remotion';
import { ChapterCard, KineticOverlay, PrincipleCard } from './Templates';

export const RemotionRoot = () => {
  return (
    <>
      <Composition
        id="ChapterCard"
        component={ChapterCard}
        durationInFrames={75}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={{
          chapterNum: '01',
          title: 'THE SILENT ADVANTAGE',
          subtitle: 'Emotional Control Over Raw Motivation',
          accent: '#00E676',
        }}
      />
      <Composition
        id="KineticOverlay"
        component={KineticOverlay}
        durationInFrames={90}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={{
          headline: 'CONTROL THE FRAME',
          accentWord: 'FRAME',
          accent: '#00E676',
        }}
      />
      <Composition
        id="PrincipleCard"
        component={PrincipleCard}
        durationInFrames={120}
        fps={30}
        width={1920}
        height={1080}
        defaultProps={{
          label: 'PSYCHOLOGICAL PRINCIPLE',
          title: 'EMOTIONAL DETACHMENT',
          body: 'Separate the signal from the noise before making a move.',
          accent: '#00E676',
        }}
      />
    </>
  );
};
