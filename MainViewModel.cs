using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using System.Formats.Tar;
using Tagger.MAUI.Models;

namespace Tagger.MAUI;

public partial class MainViewModel : ObservableObject
{
    private FileResult? modelFile;
    private FileResult? imageFile;
    private FileResult? tagsFile;
    private FileResult? configFile;

    [ObservableProperty] 
    public partial ImageSource? Image { get; set; }

    [ObservableProperty]
    public partial List<TagInfo>? GeneralTags { get; set; }
    [ObservableProperty] 
    public partial List<TagInfo>? CharacterTags { get; set; }
    [ObservableProperty] 
    public partial List<TagInfo>? RatingTags { get; set; }

    [RelayCommand]
    public async Task SelectModelPathAsync()
    {
        var file = await FilePicker.Default.PickAsync(new PickOptions
        {
            PickerTitle = "Select model.onnx",
            FileTypes = new FilePickerFileType(new Dictionary<DevicePlatform, IEnumerable<string>>
            {
                { DevicePlatform.WinUI, new[] { ".onnx" } },
                { DevicePlatform.MacCatalyst, new[] { "public.data" } }, // fallback
                { DevicePlatform.iOS, new[] { "public.data" } },
                { DevicePlatform.Android, new[] { "*/*" } }
            })
        });
        if (file is null) return;
        modelFile = file;
    }

    [RelayCommand]
    public async Task SelectImagePathAsync()
    {
        var file = await FilePicker.Default.PickAsync(new PickOptions
        {
            PickerTitle = "Select Image",
            FileTypes = FilePickerFileType.Images
        });
        if (file is null) return;

        imageFile = file;
        Image = await ImageHelper.LoadFromFileAsync(file);
    }

    [RelayCommand]
    public async Task SelectTagsPathAsync()
    {
        var file = await FilePicker.Default.PickAsync(new PickOptions
        {
            PickerTitle = "Select selected_tags.csv",
            FileTypes = new FilePickerFileType(new Dictionary<DevicePlatform, IEnumerable<string>>
            {
                { DevicePlatform.WinUI, new[] { ".csv" } },
                { DevicePlatform.MacCatalyst, new[] { "public.comma-separated-values-text" } },
                { DevicePlatform.iOS, new[] { "public.comma-separated-values-text" } },
                { DevicePlatform.Android, new[] { "*/*" } }
            })
        });
        if (file is null) return;
        tagsFile = file;
    }

    [RelayCommand]
    public async Task SelectConfigPathAsync()
    {
        var file = await FilePicker.Default.PickAsync(new PickOptions
        {
            PickerTitle = "Select config.json",
            FileTypes = new FilePickerFileType(new Dictionary<DevicePlatform, IEnumerable<string>>
            {
                { DevicePlatform.WinUI, new[] { ".json" } },
                { DevicePlatform.MacCatalyst, new[] { "public.json" } },
                { DevicePlatform.iOS, new[] { "public.json" } },
                { DevicePlatform.Android, new[] { "*/*" } }
            })
        });
        if (file is null) return;
        configFile = file;
    }

    [RelayCommand]
    public async Task InferenceAsync()
    {
        if (modelFile is null || imageFile is null || tagsFile is null || configFile is null)
            return;

        await using var modelStream = await modelFile.OpenReadAsync();
        await using var imageStream = await imageFile.OpenReadAsync();
        await using var tagsStream = await tagsFile.OpenReadAsync();
        await using var configStream = await configFile.OpenReadAsync();

        var result = await CaformerDbv4Inference.InferenceAsync(modelStream, imageStream, tagsStream, configStream);
        (GeneralTags, CharacterTags, RatingTags) = result;
        OnPropertyChanged(nameof(GeneralTags));
        OnPropertyChanged(nameof(CharacterTags));
        OnPropertyChanged(nameof(RatingTags));
    }
}
public static class ImageHelper
{
    public static async Task<ImageSource> LoadFromFileAsync(FileResult file)
    {
        await using var s = await file.OpenReadAsync();
        using var ms = new MemoryStream();
        await s.CopyToAsync(ms).ConfigureAwait(false);
        var bytes = ms.ToArray();
        return ImageSource.FromStream(() => new MemoryStream(bytes));
    }

    public static async Task<ImageSource?> LoadFromWebAsync(Uri url)
    {
        using var http = new HttpClient();
        try
        {
            var data = await http.GetByteArrayAsync(url).ConfigureAwait(false);
            return ImageSource.FromStream(() => new MemoryStream(data));
        }
        catch
        {
            return null;
        }
    }
}