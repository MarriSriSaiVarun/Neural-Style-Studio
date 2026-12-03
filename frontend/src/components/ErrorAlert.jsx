import { AlertCircle } from 'lucide-react';
import useTransferStore from '../store/useTransferStore';

export default function ErrorAlert() {
  const { status, errorMessage, resetTransfer } = useTransferStore();

  if (status !== 'error') return null;

  return (
    <div
      className="rounded-xl p-6 border border- [var(--error)]/20"
      style={{ backgroundColor: 'var(--error-light)' }}
    >
      <div className="flex items-start gap-3">
        <AlertCircle size={18} className="text- [var(--error)] shrink-0 mt-0.5" />
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium text- [var(--error)]">Transfer Failed</p>
          <p className="text-sm text- [var(--text-secondary)] mt-1">{errorMessage}</p>
          <button
            onClick={resetTransfer}
            className="mt-3 px-4 py-2 rounded-lg text-sm font-medium cursor-pointer text- [var(--error)] hover:underline transition-colors duration-200"
          >
            Try Again
          </button>
        </div>
      </div>
    </div>
  );
}
