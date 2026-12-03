import { useCallback, useState, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import { Upload, X, Sparkles, Loader2 } from 'lucide-react';
import useTransferStore from '../store/useTransferStore';
import { formatFileSize } from '../utils/formatters';
import { classifyImage } from '../api/styleTransfer';

export default function UploadSection() {
  const { contentImage, contentPreviewUrl, setContentImage, clearContentImage } = useTransferStore();
  const [classification, setClassification] = useState(null);
  const [classifying, setClassifying] = useState(false);

  // Auto-classify when a new image is uploaded
  useEffect(() => {
    if (!contentImage) {
      setClassification(null);
      return;
    }

    let cancelled = false;
    setClassifying(true);
    setClassification(null);

    classifyImage(contentImage)
      .then((result) => {
        if (!cancelled && !result.error) {
          setClassification(result);
        }
      })
      .catch(() => {
        // Classification is optional — silently ignore errors
      })
      .finally(() => {
        if (!cancelled) setClassifying(false);
      });

    return () => { cancelled = true; };
  }, [contentImage]);

  const onDrop = useCallback(
    (acceptedFiles) => {
      if (acceptedFiles.length > 0) {
        setContentImage(acceptedFiles[0]);
      }
    },
    [setContentImage]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.png', '.jpg', '.jpeg', '.webp'] },
    maxSize: 20 * 1024 * 1024,
    multiple: false,
  });

  const handleClear = () => {
    clearContentImage();
    setClassification(null);
    setClassifying(false);
  };

  return (
    <div className="glass-card">
      <h2 className="text-sm font-medium text- [var(--text)] mb-4">Upload Image</h2>

      {contentPreviewUrl ? (
        <div className="relative rounded-lg overflow-hidden">
          <img
            src={contentPreviewUrl}
            alt="Content preview"
            className="w-full h-64 object-cover"
          />
          <div className="absolute inset-0 bg- gradient-to-t from-black/40 to-transparent" />
          <div className="absolute bottom-3 left-3 text-white">
            {contentImage?.name && (
              <p className="text-sm font-medium truncate max-w- [200px]">{contentImage.name}</p>
            )}
            {contentImage?.size && (
              <p className="text-xs text-white/60 mt-0.5">{formatFileSize(contentImage.size)}</p>
            )}
          </div>
          <button
            onClick={handleClear}
            className="absolute top-3 right-3 w-7 h-7 rounded-full bg-black/40 flex items-center justify-center text-white/80 hover:text-white hover:bg-red-500/80 transition-colors duration-200 cursor-pointer"
          >
            <X size={14} />
          </button>

          {/* Art Style Classification Badge */}
          {classifying && (
            <div className="absolute top-3 left-3 px-3 py-1.5 rounded-full bg-black/50 backdrop-blur-sm flex items-center gap-1.5 text-white text-xs">
              <Loader2 size={12} className="animate-spin" />
              <span>Analyzing style...</span>
            </div>
          )}
          {classification && !classifying && (
            <div className="absolute top-3 left-3 px-3 py-1.5 rounded-full bg- [var(--accent)]/80 backdrop-blur-sm flex items-center gap-1.5 text-white text-xs font-medium shadow-lg">
              <Sparkles size={12} />
              <span>{classification.predicted_style.replace(/_/g, ' ')}</span>
              <span className="text-white/70 ml-0.5">{classification.confidence}%</span>
            </div>
          )}
        </div>
      ) : (
        <div
          {...getRootProps()}
          className={`flex flex-col items-center justify-center gap-3 p-8 rounded-lg cursor-pointer border border-dashed transition-colors duration-200 ${
            isDragActive
              ? 'border- [var(--accent)] bg- [var(--accent)]/5'
              : 'border- [var(--border)] hover:border- [var(--accent)]'
          }`}
        >
          <input {...getInputProps()} />
          <Upload size={24} className="text- [var(--text-muted)]" />
          <div className="text-center">
            <p className="text-sm font-medium text- [var(--text-secondary)]">
              {isDragActive ? 'Drop your image here' : 'Drag & drop your image'}
            </p>
            <p className="text-xs text- [var(--text-muted)] mt-1">
              or click to browse &bull; PNG, JPG, WebP up to 20MB
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
