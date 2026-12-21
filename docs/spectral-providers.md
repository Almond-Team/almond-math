# Изолированные профили сравнения

[Реестр](../tools/spectral/sources.json) фиксирует GitHub-репозитории, полные ревизии, SHA-256 исходных архивов и пути уведомлений для VkFFT, pocketfft и MikkTSpace. При первичном получении запустите в корне проекта `./tools/spectral/prepare.ps1 -Download`. Скрипт хранит снимки в `build/spectral/sources` и извлекает только перечисленные файлы в `build/spectral/providers`. Подготовка без флага работает офлайн. Для отдельного кеша допустим параметр `-Cache`. При несовпадении хеша проверьте происхождение архива до обновления реестра.

Для повторной проверки на Windows с установленными Almond Build, MSVC, Slang и Vulkan SDK выполните следующие команды.

```powershell
./tools/spectral/test-prepare.ps1
./tools/spectral/prepare.ps1
almond build project --offline --profile release-spectral-compare --target almond-math-domain-tests
./build/almond/xmake/profile-release-spectral-compare/artifacts/bin/almond-math-domain-tests.exe
almond build project --offline --profile release-gpu-compare --target almond-math-gpu-tests
$package = ./tools/gpu/build.ps1
./build/almond/xmake/profile-release-gpu-compare/artifacts/bin/almond-math-gpu-tests.exe $package.Path --offline
```

Контроль FP64 сравнивает сдвинутый импульс длины 4 с точным комплексным спектром. Профиль GPU дополнительно проверяет версию VkFFT 1.3.4 и инициализацию glslang из Vulkan SDK. Офлайн-тест не запускает преобразования VkFFT на устройстве. Заголовки поставщиков закрыты внутри тестовых единиц трансляции. Обычные профили не читают эти файлы.

Сохраняйте уведомления из `VkFFT/LICENSE` и самих заголовков VkFFT, `pocketfft/LICENSE.md` и начала `pocketfft_hdronly.h`, а также из обоих файлов MikkTSpace. Исходные пути в реестре указаны относительно корня соответствующего снимка.

После сборки release-gpu-compare и release-gpu запустите `./tools/spectral/check-vkfft.ps1`. Для воспроизведения замеров зафиксированы Windows Vulkan SDK 1.3.283.0, glslang 14.2.0 из VULKAN_SDK, хеши входных библиотек SDK, интерфейса C, лицензии и заголовков в [vkfft.json](../tools/spectral/vkfft.json). Интерфейс glslang содержит уведомление BSD-2-Clause. Проверка относится к конкретному профилю сравнения. Базовый профиль не требует этой ревизии glslang. Обе сборки проверены с `--offline`. Тест pocketfft дополнительно сверяет оба знака и все частоты FP64 вплоть до длины 65537.
