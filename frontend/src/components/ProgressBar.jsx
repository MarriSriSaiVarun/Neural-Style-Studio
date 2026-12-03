import useTransferStore from '../store/useTransferStore';

export default function ProgressBar() {
  const { status, progress, currentIteration, totalIterations, statusMessage, elapsedSeconds } =
    useTransferStore();

  if (status !== 'processing' && status !== 'uploading') return null;

  return (
    <div className="glass-card">
      <div className="flex items-center justify-between mb-3">
        <p className="text-sm font-medium text- [var(--text)]">{statusMessage}</p>
        <span className="text-lg font-medium text- [var(--accent)]">{progress}%</span>
      </div>

      <div className="h-1.5 rounded-full bg- [var(--border)] overflow-hidden">
        <div
          className="h-full rounded-full bg- [var(--accent)] transition-all duration-500 ease-out"
          style={{ width: `${progress}%` }}
        />
      </div>

      <div className="flex items-center justify-between mt-3 text-xs text- [var(--text-muted)]">
        <div>
          {totalIterations > 0 && (
            <span>Iteration {currentIteration} / {totalIterations}</span>
          )}
        </div>
        {elapsedSeconds != null && <span>{Math.round(elapsedSeconds)}s elapsed</span>}
      </div>
    </div>
  );
}
