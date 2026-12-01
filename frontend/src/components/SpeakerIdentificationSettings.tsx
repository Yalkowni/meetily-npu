import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';

interface DiarizationStatus {
  enabled: boolean;
  model_downloaded: boolean;
  active_device: 'cpu' | 'npu' | 'gpu' | null;
}

const DEVICE_NAMES = { cpu: 'CPU', npu: 'Intel NPU', gpu: 'Intel GPU' } as const;

// Speaker identification toggle: labels transcript lines "Speaker 1", "Speaker 2", ...
export function SpeakerIdentificationSettings() {
  const [status, setStatus] = useState<DiarizationStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await invoke<DiarizationStatus>('diarization_get_status'));
    } catch (err) {
      console.error('Failed to get speaker identification status:', err);
    }
  }, []);

  useEffect(() => {
    refresh();
    const unlisten = listen<{ downloaded: number; total: number }>(
      'diarization-model-download-progress',
      (event) => setProgress(Math.round((event.payload.downloaded / event.payload.total) * 100))
    );
    return () => {
      unlisten.then(fn => fn());
    };
  }, [refresh]);

  if (!status) return null;

  const toggle = async () => {
    if (busy) return;
    setBusy(true);
    try {
      const next = await invoke<DiarizationStatus>('diarization_set_enabled', { enabled: !status.enabled });
      setStatus(next);
      toast.success(next.enabled ? 'Speaker identification on' : 'Speaker identification off', {
        description: next.enabled ? 'Applies to new recordings and imports' : undefined,
        duration: 3000
      });
    } catch (err) {
      toast.error('Failed to change speaker identification', {
        description: err instanceof Error ? err.message : String(err),
        duration: 5000
      });
      refresh();
    } finally {
      setBusy(false);
      setProgress(null);
    }
  };

  return (
    <div className="mt-6 rounded-lg border border-gray-200 bg-white p-4">
      <div className="flex items-center justify-between">
        <div className="pr-4">
          <h4 className="text-sm font-semibold text-gray-900">Speaker identification</h4>
          <p className="text-xs text-gray-500">
            Labels transcript lines as Speaker 1, Speaker 2, … on this device.
            {!status.model_downloaded && ' Turning it on downloads a 25 MB voice model once.'}
          </p>
        </div>
        <button
          onClick={toggle}
          disabled={busy}
          role="switch"
          aria-checked={status.enabled}
          className={`relative inline-flex h-6 w-11 flex-shrink-0 rounded-full transition-colors ${
            status.enabled ? 'bg-blue-600' : 'bg-gray-300'
          } ${busy ? 'opacity-60 cursor-wait' : ''}`}
        >
          <span
            className={`inline-block h-5 w-5 transform rounded-full bg-white shadow mt-0.5 transition-transform ${
              status.enabled ? 'translate-x-5' : 'translate-x-0.5'
            }`}
          />
        </button>
      </div>
      {busy && progress !== null && (
        <p className="text-xs text-blue-600 mt-2">Downloading voice model… {progress}%</p>
      )}
      {status.enabled && !busy && (
        <p className="text-xs text-gray-600 mt-2">
          {status.active_device
            ? <>Voice model running on <span className="font-medium">{DEVICE_NAMES[status.active_device]}</span>. </>
            : null}
          Works best when people speak in turns; overlapping speech may be attributed to one speaker.
          Click a speaker label in a meeting&apos;s transcript to give it a name.
        </p>
      )}
      <SavedVoices />
    </div>
  );
}

interface SavedVoice {
  name: string;
  meetings: number;
}

// Voices the user named; recordings label matching speakers with these names.
function SavedVoices() {
  const [voices, setVoices] = useState<SavedVoice[]>([]);

  const refresh = useCallback(() => {
    invoke<SavedVoice[]>('voices_list').then(setVoices).catch(() => setVoices([]));
  }, []);

  useEffect(() => {
    refresh();
    const unlisten = listen('speakers-changed', refresh);
    return () => {
      unlisten.then(fn => fn());
    };
  }, [refresh]);

  if (voices.length === 0) return null;

  const forget = async (name: string) => {
    try {
      await invoke('voices_delete', { name });
      toast.success(`Forgot ${name}'s voice`);
      refresh();
    } catch (err) {
      toast.error('Could not remove the voice', { description: String(err) });
    }
  };

  return (
    <div className="mt-3 border-t border-gray-100 pt-3">
      <p className="text-xs font-medium text-gray-700">Remembered voices</p>
      <p className="text-xs text-gray-500 mb-2">New recordings label these people by name. Stored only on this computer.</p>
      <ul className="space-y-1">
        {voices.map(v => (
          <li key={v.name} className="flex items-center justify-between text-sm">
            <span>
              {v.name} <span className="text-xs text-gray-500">({v.meetings} meeting{v.meetings === 1 ? '' : 's'})</span>
            </span>
            <button onClick={() => forget(v.name)} className="text-xs text-red-600 hover:underline">Forget</button>
          </li>
        ))}
      </ul>
    </div>
  );
}
