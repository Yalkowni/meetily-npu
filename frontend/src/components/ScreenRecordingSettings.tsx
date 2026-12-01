import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';

interface ScreenSettings {
  enabled: boolean;
  display: number;
  fps: number;
  maxWidth: number;
}

interface ScreenStatus {
  supported: boolean;
  settings: ScreenSettings;
  displays: number;
  recording: boolean;
  encoder: string | null;
}

const FPS_OPTIONS = [5, 10, 15, 30];

// Also record the screen while a meeting is recorded (saved next to the audio as one video).
export function ScreenRecordingSettings() {
  const [status, setStatus] = useState<ScreenStatus | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await invoke<ScreenStatus>('screen_recording_get_status'));
    } catch (err) {
      console.error('Failed to get screen recording status:', err);
    }
  }, []);

  useEffect(() => {
    refresh();
    const unlistenChanged = listen('screen-recording-changed', () => refresh());
    const unlistenError = listen<string>('screen-recording-error', event =>
      toast.error('Screen recording problem', { description: event.payload, duration: 6000 })
    );
    return () => {
      unlistenChanged.then(fn => fn());
      unlistenError.then(fn => fn());
    };
  }, [refresh]);

  if (!status || !status.supported) return null;
  const { settings } = status;

  const save = async (next: ScreenSettings) => {
    try {
      setStatus(await invoke<ScreenStatus>('screen_recording_set_settings', { settings: next }));
    } catch (err) {
      toast.error('Could not update screen recording', {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const minutesPerGb = settings.fps <= 10 ? '2–4 hours' : '1–2 hours';

  return (
    <div className="mt-6 rounded-lg border border-gray-200 bg-white p-4">
      <div className="flex items-center justify-between">
        <div className="pr-4">
          <h4 className="text-sm font-semibold text-gray-900">Record the screen too</h4>
          <p className="text-xs text-gray-500">
            Saves a video of your screen with the meeting audio in the meeting's folder. Encoded on the graphics
            chip, so it barely uses the CPU. About {minutesPerGb} per GB.
          </p>
        </div>
        <button
          onClick={() => save({ ...settings, enabled: !settings.enabled })}
          role="switch"
          aria-checked={settings.enabled}
          className={`relative inline-flex h-6 w-11 flex-shrink-0 rounded-full transition-colors ${
            settings.enabled ? 'bg-blue-600' : 'bg-gray-300'
          }`}
        >
          <span
            className={`inline-block h-5 w-5 transform rounded-full bg-white shadow mt-0.5 transition-transform ${
              settings.enabled ? 'translate-x-5' : 'translate-x-0.5'
            }`}
          />
        </button>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-4 text-sm">
        {status.displays > 1 && (
          <label className="flex items-center gap-2">
            Display
            <select
              className="rounded-md border border-gray-300 bg-white px-2 py-1"
              value={settings.display}
              onChange={e => save({ ...settings, display: Number(e.target.value) })}
            >
              {Array.from({ length: status.displays }, (_, i) => (
                <option key={i} value={i}>Display {i + 1}</option>
              ))}
            </select>
          </label>
        )}
        <label className="flex items-center gap-2">
          Frame rate
          <select
            className="rounded-md border border-gray-300 bg-white px-2 py-1"
            value={settings.fps}
            onChange={e => save({ ...settings, fps: Number(e.target.value) })}
          >
            {FPS_OPTIONS.map(fps => (
              <option key={fps} value={fps}>{fps} fps</option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2">
          Size
          <select
            className="rounded-md border border-gray-300 bg-white px-2 py-1"
            value={settings.maxWidth}
            onChange={e => save({ ...settings, maxWidth: Number(e.target.value) })}
          >
            <option value={1280}>Up to 1280 wide</option>
            <option value={1920}>Up to 1920 wide</option>
            <option value={3840}>Full resolution</option>
          </select>
        </label>
      </div>

      <p className="mt-3 text-xs text-gray-600">
        {status.recording ? 'Recording the screen now.' : 'Meeting detection can also offer "Record + screen" for a single call.'}
        {status.encoder && <> Encoder: {status.encoder}.</>}
      </p>
    </div>
  );
}
