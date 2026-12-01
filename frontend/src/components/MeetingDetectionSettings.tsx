import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';

type DetectionMode = 'off' | 'ask' | 'auto';

interface DetectionSettings {
  mode: DetectionMode;
  autoStop: boolean;
  apps: Record<string, boolean>;
}

interface DetectionStatus {
  supported: boolean;
  settings: DetectionSettings;
  apps: { id: string; name: string; enabled: boolean }[];
  activeCalls: string[];
}

const MODES: { value: DetectionMode; label: string; description: string }[] = [
  { value: 'off', label: 'Off', description: 'Start recordings yourself.' },
  { value: 'ask', label: 'Ask me', description: 'Show a small prompt with a Record button when a call starts.' },
  { value: 'auto', label: 'Record automatically', description: 'Start recording as soon as a call starts.' },
];

// Notices calls in Zoom, Teams, Google Meet, ... (by which app is using the microphone) and
// offers to record them.
export function MeetingDetectionSettings() {
  const [status, setStatus] = useState<DetectionStatus | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await invoke<DetectionStatus>('meeting_detection_get_status'));
    } catch (err) {
      console.error('Failed to get meeting detection status:', err);
    }
  }, []);

  useEffect(() => {
    refresh();
    const unlisten = listen('meeting-detection-changed', () => refresh());
    return () => {
      unlisten.then(fn => fn());
    };
  }, [refresh]);

  if (!status || !status.supported) return null;
  const { settings } = status;

  const save = async (next: DetectionSettings) => {
    try {
      setStatus(await invoke<DetectionStatus>('meeting_detection_set_settings', { settings: next }));
    } catch (err) {
      toast.error('Could not update meeting detection', {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  return (
    <div className="mt-6 rounded-lg border border-gray-200 bg-white p-4">
      <h4 className="text-sm font-semibold text-gray-900">Meeting detection</h4>
      <p className="text-xs text-gray-500">
        Notices when a meeting app starts using your microphone. Remember that many places require everyone's
        consent before a call is recorded.
      </p>

      <div className="mt-3 space-y-2">
        {MODES.map(mode => (
          <label key={mode.value} className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="meeting-detection-mode"
              className="mt-1"
              checked={settings.mode === mode.value}
              onChange={() => save({ ...settings, mode: mode.value })}
            />
            <span>
              <span className="text-sm text-gray-900">{mode.label}</span>
              <span className="block text-xs text-gray-500">{mode.description}</span>
            </span>
          </label>
        ))}
      </div>

      {settings.mode !== 'off' && (
        <>
          <label className="mt-4 flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={settings.autoStop}
              onChange={() => save({ ...settings, autoStop: !settings.autoStop })}
            />
            <span className="text-sm text-gray-900">Stop recording when the call ends</span>
          </label>

          <p className="mt-4 text-xs font-medium text-gray-700">Apps</p>
          <div className="mt-1 grid grid-cols-2 gap-1">
            {status.apps.map(app => (
              <label key={app.id} className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={app.enabled}
                  onChange={() => save({ ...settings, apps: { ...settings.apps, [app.id]: !app.enabled } })}
                />
                <span className="text-sm text-gray-800">
                  {app.name}
                  {app.id === 'browser' && <span className="text-xs text-gray-500"> (any website using the mic)</span>}
                </span>
              </label>
            ))}
          </div>

          <p className="mt-3 text-xs text-gray-600">
            {status.activeCalls.length > 0
              ? <>In a call now: <span className="font-medium">{status.activeCalls.join(', ')}</span></>
              : 'No call detected right now.'}
          </p>
        </>
      )}
    </div>
  );
}
