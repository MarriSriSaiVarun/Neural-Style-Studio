import { useEffect, useRef } from 'react';
import { getTransferStatus, getTransferResult } from '../api/styleTransfer';

export default function usePolling(taskId, { interval = 2000, onProgress, onComplete, onError }) {
  const intervalRef = useRef(null);

  useEffect(() => {
    if (!taskId) return;

    const poll = async () => {
      try {
        const status = await getTransferStatus(taskId);
        if (onProgress) onProgress(status);

        if (status.state === 'completed') {
          clearInterval(intervalRef.current);
          try {
            const blob = await getTransferResult(taskId);
            if (onComplete) onComplete(blob);
          } catch (err) {
            if (onError) onError('Failed to download result');
          }
        } else if (status.state === 'failed') {
          clearInterval(intervalRef.current);
          if (onError) onError(status.error || 'Transfer failed');
        } else if (status.state === 'cancelled') {
          clearInterval(intervalRef.current);
          if (onError) onError('Transfer was cancelled');
        }
      } catch (err) {
        if (err.message === 'Task not found' || err.message.includes('404')) {
          clearInterval(intervalRef.current);
          if (onError) onError('Task was lost or server restarted. Please generate again.');
        }
        // Other Network errors - keep polling temporarily
      }
    };

    poll();
    intervalRef.current = setInterval(poll, interval);

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [taskId, interval]);
}
