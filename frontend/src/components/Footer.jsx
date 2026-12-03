export default function Footer() {
  return (
    <footer className="relative z-10 border-t border- [var(--border)]">
      <div className="max-w-6xl mx-auto px-6 py-6 text-center space-y-1">
        <p className="text-xs text- [var(--text-muted)]">
          Neural Style Studio &mdash; Powered by PyTorch
        </p>
        <p className="text-[10px] text- [var(--text-muted)] opacity-60">
          Style Transfer: VGG19 (Gatys) + AdaIN &nbsp;|&nbsp; Art Classification: EfficientNet-B3
        </p>
      </div>
    </footer>
  );
}
