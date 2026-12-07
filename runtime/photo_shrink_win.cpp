// Shrinking a stored camera photo (photo_quality.c photo_shrink_saves) with the Windows Imaging Component: decode the
// JPEG, scale it to w x h (Fant, which averages every source pixel when shrinking), encode it again at 4:4:4 like the
// game's photos (set photo_color) and replace the file. The quality starts at 95 and falls by 5 until the file fits
// `limit` bytes, as the game's own encoder searches it, down to 5: at 30 a busy 1920x1080 photo
// did not fit the game's own 64 KiB limit (photo_hq off).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>

#include <string>
#include <vector>

extern "C" {
#include "host.h"
}

namespace {

std::wstring wide(const char *utf8) {
    int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, NULL, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, utf8, -1, &w[0], n);
    return w;
}

template <class T> struct Com {
    T *p = nullptr;
    ~Com() {
        if (p) p->Release();
    }
    T **operator&() { return &p; }
    T *operator->() { return p; }
};

// The scaled picture encoded at `quality` into memory; empty on failure.
std::vector<BYTE> encode(IWICImagingFactory *f, IWICBitmapSource *src, UINT w, UINT h, float quality) {
    std::vector<BYTE> out;
    Com<IStream> mem;
    Com<IWICBitmapEncoder> enc;
    Com<IWICBitmapFrameEncode> frame;
    Com<IPropertyBag2> props;
    if (FAILED(CreateStreamOnHGlobal(NULL, TRUE, &mem)) ||
        FAILED(f->CreateEncoder(GUID_ContainerFormatJpeg, NULL, &enc)) ||
        FAILED(enc->Initialize(mem.p, WICBitmapEncoderNoCache)) || FAILED(enc->CreateNewFrame(&frame, &props)))
        return out;
    PROPBAG2 opt[2] = {};
    VARIANT val[2] = {};   // VT_EMPTY, as VariantInit leaves them (that is in oleaut32, not linked)
    opt[0].pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    val[0].vt = VT_R4;
    val[0].fltVal = quality;
    opt[1].pstrName = const_cast<LPOLESTR>(L"JpegYCrCbSubsampling");
    val[1].vt = VT_UI1;
    val[1].bVal = WICJpegYCrCbSubsampling444;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    if (FAILED(props->Write(2, opt, val)) || FAILED(frame->Initialize(props.p)) || FAILED(frame->SetSize(w, h)) ||
        FAILED(frame->SetPixelFormat(&fmt)) || FAILED(frame->WriteSource(src, NULL)) || FAILED(frame->Commit()) ||
        FAILED(enc->Commit()))
        return out;
    STATSTG st;
    LARGE_INTEGER zero = {};
    if (FAILED(mem->Stat(&st, STATFLAG_NONAME)) || FAILED(mem->Seek(zero, STREAM_SEEK_SET, NULL))) return out;
    out.resize((size_t)st.cbSize.QuadPart);
    ULONG got = 0;
    if (FAILED(mem->Read(out.data(), (ULONG)out.size(), &got)) || got != out.size()) out.clear();
    return out;
}

}   // namespace

// The picture of the JPEG at `path` scaled to w x h and encoded to fit `limit` bytes; empty when that fails.
static std::vector<BYTE> shrunk(const std::wstring &path, UINT w, UINT h, uint32_t limit) {
    std::vector<BYTE> jpg;
    Com<IWICImagingFactory> f;
    Com<IWICBitmapDecoder> dec;
    Com<IWICBitmapFrameDecode> frame;
    Com<IWICBitmapScaler> scaler;
    Com<IWICFormatConverter> bgr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, NULL, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f))) ||
        FAILED(f->CreateDecoderFromFilename(path.c_str(), NULL, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec)) ||
        FAILED(dec->GetFrame(0, &frame)) || FAILED(f->CreateBitmapScaler(&scaler)) ||
        FAILED(scaler->Initialize(frame.p, w, h, WICBitmapInterpolationModeFant)) ||
        FAILED(f->CreateFormatConverter(&bgr)) ||
        FAILED(bgr->Initialize(scaler.p, GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, NULL, 0,
                               WICBitmapPaletteTypeCustom)))
        return jpg;
    for (int q = 95; q >= 5; q -= 5) {
        jpg = encode(f.p, bgr.p, w, h, q / 100.0f);
        if (jpg.empty() || jpg.size() <= limit) break;
    }
    if (jpg.size() > limit) jpg.clear();
    return jpg;
}

// 1 when the file at `path` was replaced by its picture scaled to w x h, 0 when it was left as it was.
extern "C" int photo_shrink(const char *path, uint32_t w, uint32_t h, uint32_t limit) {
    HRESULT init = CoInitializeEx(NULL, COINIT_MULTITHREADED);
    std::wstring wpath = wide(path);
    std::vector<BYTE> jpg = shrunk(wpath, w, h, limit);   // the decoder has let go of the file on return
    if (SUCCEEDED(init)) CoUninitialize();
    if (jpg.empty()) return 0;
    // A new file in place of the old name: the working copy's files may be hard links to the committed save, which
    // keeps its bytes until the game commits.
    std::wstring tmp = wpath + L".shrink";
    HANDLE fh = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) return 0;
    DWORD wrote = 0;
    BOOL ok = WriteFile(fh, jpg.data(), (DWORD)jpg.size(), &wrote, NULL) && wrote == jpg.size();
    CloseHandle(fh);
    if (ok && MoveFileExW(tmp.c_str(), wpath.c_str(), MOVEFILE_REPLACE_EXISTING)) return 1;
    DeleteFileW(tmp.c_str());
    return 0;
}
