import { Loader2, Sparkles } from 'lucide-react';
import useTransferStore from '../store/useTransferStore';

export default function GenerateButton() {
  const { contentImage, selectedStyleId, customStyleImage, status, startTransfer } =
    useTransferStore();

  const canStart = contentImage && (selectedStyleId || customStyleImage) && status === 'idle';
  const isProcessing = status === 'uploading' || status === 'processing';

  return (
    <button
      onClick={canStart ? startTransfer : undefined}
      disabled={!canStart && !isProcessing}
      className={`px-8 py-3 rounded-lg text-sm font-medium transition-colors duration-200 inline-flex items-center gap-2 ${
        canStart
          ? 'bg- [var(--accent)] hover:bg- [var(--accent-hover)] text-white cursor-pointer'
          : isProcessing
            ? 'bg- [var(--accent)] text-white/80 cursor-default'
            : 'bg- [var(--border)] text- [var(--text-muted)] cursor-not-allowed'
      }`}
    >
      {isProcessing ? (
        <>
          <Loader2 size={16} className="animate-spin" />
          {status === 'uploading' ? 'Uploading...' : 'Generating...'}
        </>
      ) : (
        <>
          <Sparkles size={16} />
          Generate Artwork
        </>
      )}
    </button>
  );
}
