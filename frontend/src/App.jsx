import { useEffect } from 'react';
import { Toaster } from 'react-hot-toast';

import useThemeStore from './store/useThemeStore';
import useTransferStore from './store/useTransferStore';
import useGalleryStore from './store/useGalleryStore';
import usePolling from './hooks/usePolling';
import { PRESET_STYLES } from './utils/constants';

import Header from './components/Header';
import Footer from './components/Footer';
import Logo from './components/Logo';
import AnimatedBackground from './components/AnimatedBackground';
import UploadSection from './components/UploadSection';
import StylePicker from './components/StylePicker';
import ControlsPanel from './components/ControlsPanel';
import GenerateButton from './components/GenerateButton';
import ProgressBar from './components/ProgressBar';
import ErrorAlert from './components/ErrorAlert';
import ResultSection from './components/ResultSection';
import ComparisonView from './components/ComparisonView';
import Gallery from './components/Gallery';

function PollHandler() {
  const { taskId, updateProgress, setCompleted, setError } = useTransferStore();

  usePolling(taskId, {
    interval: 1500,
    onProgress: updateProgress,
    onComplete: (blob) => {
      setCompleted(blob);
      const state = useTransferStore.getState();
      const styleName = state.selectedStyleId
        ? PRESET_STYLES.find((s) => s.id === state.selectedStyleId)?.name || 'Custom'
        : 'Custom Style';
      useGalleryStore.getState().addItem({
        styleName,
        resultUrl: state.resultImageUrl,
        contentUrl: state.contentPreviewUrl,
      });
    },
    onError: (msg) => setError(msg),
  });

  return null;
}

export default function App() {
  const theme = useThemeStore((s) => s.theme);
  const status = useTransferStore((s) => s.status);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  const isWorking = status === 'uploading' || status === 'processing';
  const isDone = status === 'completed';
  const isError = status === 'error';

  return (
    <div className="min-h-screen flex flex-col overflow-x-hidden">

      {/* ===== Animated background ===== */}
      <AnimatedBackground />
      <div className="noise-overlay" />
      <div className="vignette" />

      <Toaster
        position="top-right"
        toastOptions={{
          style: {
            background: 'var(--bg-card)',
            color: 'var(--text)',
            border: '1px solid var(--border)',
            fontSize: '14px',
            backdropFilter: 'blur(20px)',
          },
        }}
      />
      <PollHandler />
      <Header />

      <main className="flex-1 relative z-10">
        <div className="max-w-6xl mx-auto px-6 py-10 space-y-10">

          {/* Hero */}
          <section className="relative text-center py-16 animate-fade-in">
            {/* Hero logo with spinning ring */}
            <div className="flex justify-center mb-6">
              <div className="relative">
                {/* Outer rotating ring */}
                <svg
                  className="hero-ring absolute inset-0 w-full h-full"
                  viewBox="0 0 100 100"
                  fill="none"
                >
                  <circle
                    cx="50" cy="50" r="46"
                    stroke="url(#ring-grad)"
                    strokeWidth="0.5"
                    strokeDasharray="8 12"
                    opacity="0.3"
                  />
                  <defs>
                    <linearGradient id="ring-grad" x1="0" y1="0" x2="100" y2="100">
                      <stop offset="0%" stopColor="var(--accent)" />
                      <stop offset="50%" stopColor="#8b5cf6" />
                      <stop offset="100%" stopColor="#06b6d4" />
                    </linearGradient>
                  </defs>
                </svg>
                <div className="hero-logo rounded-2xl p-4">
                  <Logo size={64} />
                </div>
              </div>
            </div>

            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight">
              <span className="gradient-text">Neural Style</span>{' '}
              <span className="text -[var(--text)]">Studio</span>
            </h1>
            <p className="text-sm sm:text-base text -[var(--text-secondary)] mt-4 max-w-lg mx-auto leading-relaxed">
              Transform your photos into stunning artworks using AI-powered
              neural style transfer.
            </p>

            {/* Decorative gradient line */}
            <div className="flex justify-center mt-8">
              <div
                className="h-px w-32 rounded-full"
                style={{
                  background: 'linear-gradient(90deg, transparent, var(--accent), #8b5cf6, transparent)',
                }}
              />
            </div>
          </section>

          {/* Upload + Style Selection */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-fade-in animate-fade-in-delay-1">
            <UploadSection />
            <StylePicker />
          </section>

          {/* Controls */}
          <section className="animate-fade-in animate-fade-in-delay-2">
            <ControlsPanel />
          </section>

          {/* Generate */}
          <section className="flex justify-center animate-fade-in animate-fade-in-delay-3">
            <GenerateButton />
          </section>

          {/* Progress */}
          {isWorking && (
            <section className="animate-fade-in">
              <ProgressBar />
            </section>
          )}

          {/* Error */}
          {isError && (
            <section className="animate-fade-in">
              <ErrorAlert />
            </section>
          )}

          {/* Result */}
          {isDone && (
            <section className="space-y-6 animate-fade-in">
              <ResultSection />
              <ComparisonView />
            </section>
          )}

          {/* Gallery */}
          <section className="animate-fade-in animate-fade-in-delay-4">
            <Gallery />
          </section>
        </div>
      </main>

      <Footer />
    </div>
  );
}
