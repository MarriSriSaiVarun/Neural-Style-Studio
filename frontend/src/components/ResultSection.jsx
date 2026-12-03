import { Download, RefreshCw, ImagePlus } from 'lucide-react';
import useTransferStore from '../store/useTransferStore';

export default function ResultSection() {
  const { status, resultImageUrl, resultBlob, resetTransfer, resetAll } = useTransferStore();

  if (status !== 'completed' || !resultImageUrl) return null;

  const handleDownload = () => {
    if (!resultBlob) return;
    const url = URL.createObjectURL(resultBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `stylized_artwork_${Date.now()}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="glass-card">
      <h2 className="text-sm font-medium text- [var(--text)] mb-4">Result</h2>

      <div className="rounded-lg overflow-hidden">
        <img src={resultImageUrl} alt="Stylized result" className="w-full" />
      </div>

      <div className="flex flex-wrap items-center justify-center gap-3 mt-5">
        <button
          onClick={handleDownload}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium bg- [var(--accent)] text-white hover:bg- [var(--accent-hover)] transition-colors duration-200 cursor-pointer"
        >
          <Download size={15} />
          Download
        </button>
        <button
          onClick={resetTransfer}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium border border- [var(--border)] text- [var(--text-secondary)] hover:text- [var(--text)] hover:bg- [var(--border)] transition-colors duration-200 cursor-pointer"
        >
          <RefreshCw size={15} />
          Try Different Style
        </button>
        <button
          onClick={resetAll}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium text- [var(--text-secondary)] hover:text- [var(--text)] hover:bg- [var(--border)] transition-colors duration-200 cursor-pointer"
        >
          <ImagePlus size={15} />
          New Image
        </button>
      </div>
    </div>
  );
}
