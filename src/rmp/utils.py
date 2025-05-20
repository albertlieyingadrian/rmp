import json
import os
from copy import deepcopy
from io import BytesIO

try:
    from google.cloud import storage
except ModuleNotFoundError:
    print("google.cloud is not imported")


###########
# GENERAL #
###########

def load_config(file_name="default"):
    path_config = os.path.join(os.path.dirname(__file__), f"../../configs/{file_name}.json")
    with open(path_config, 'r') as f:
        configuration = json.load(f)
    return configuration


def get_key(path):
    with open(path, 'r') as f:
        key = f.readline().strip()
    return key


########
# DATA #
########

def get_df_subset(df, subset_dict):
    subset = deepcopy(df)
    for k, v in subset_dict.items():
        if isinstance(v, list):
            subset = subset[subset[k].isin(v)]
        else:
            subset = subset[subset[k] == v]
    return subset


##################
# GOOGLE STORAGE #
##################

def gs_blob_exists(bucket_name, dir_save, name_destination_blob=None):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    name_file = dir_save if name_destination_blob is None else f"{dir_save}{name_destination_blob}"
    blob = bucket.blob(name_file)
    return blob.exists()


def gs_create_folder(bucket_name, dir_save, rewrite=False):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(dir_save)
    if not rewrite and blob.exists():
        print(f"GS folder already exists: {dir_save}")
        return
    blob.upload_from_string('')
    print(f"GS folder created: {dir_save}")


def gs_create_folders(bucket_name, dir_save, rewrite=False):
    folders = dir_save.split('/')
    seen = []
    for folder in folders:
        if folder == '':
            return
        seen.append(folder)
        curr_folder = f"{'/'.join(seen)}/"
        gs_create_folder(bucket_name, dir_save=curr_folder, rewrite=rewrite)


def gs_blobs(bucket_name, dir_save):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    return bucket.list_blobs(prefix=dir_save)


def gs_upload_file(bucket_name, path_destination_blob, path_local, rewrite=False, verbose=False):
    """Uploads a file to the bucket."""
    # The ID of your GCS bucket
    # bucket_name = "your-bucket-name"
    # The path to your file to upload
    # path_local = "local/path/to/file"
    # The ID of your GCS object
    # path_destination_blob = "storage-object-name"
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(path_destination_blob)

    # Optional: set a generation-match precondition to avoid potential race conditions
    # and data corruptions. The request to upload is aborted if the object's
    # generation number does not match your precondition. For a destination
    # object that does not yet exist, set the if_generation_match precondition to 0.
    # If the destination object already exists in your bucket, set instead a
    # generation-match precondition using its generation number.
    if not rewrite and blob.exists():
        if verbose:
            print(f"GS blob already exists: {path_destination_blob}")
        return

    blob.upload_from_filename(path_local)
    if verbose:
        print(f"File {path_local} uploaded to {path_destination_blob}")


def gs_upload(bucket_name, path_destination_blob, contents, rewrite=False):
    """Uploads a file to the bucket."""
    # The ID of your GCS bucket
    # bucket_name = "your-bucket-name"
    # The path to your file to upload
    # path_local = "local/path/to/file"
    # The ID of your GCS object
    # path_destination_blob = "storage-object-name"
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(path_destination_blob)

    # Optional: set a generation-match precondition to avoid potential race conditions
    # and data corruptions. The request to upload is aborted if the object's
    # generation number does not match your precondition. For a destination
    # object that does not yet exist, set the if_generation_match precondition to 0.
    # If the destination object already exists in your bucket, set instead a
    # generation-match precondition using its generation number.
    if not rewrite and blob.exists():
        print(f"GS blob already exists: {path_destination_blob}")
        return
    blob.upload_from_string(contents)
    print(f"Uploaded to: {path_destination_blob}")


def gs_download(bucket_name, name_source_blob, name_destination_file):
    """Downloads a blob from the bucket."""
    # The ID of your GCS bucket
    # bucket_name = "your-bucket-name"

    # The ID of your GCS object
    # name_source_blob = "storage-object-name"

    # The path to which the file should be downloaded
    # name_destination_file = "local/path/to/file"

    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    # Construct a client side representation of a blob.
    # Note `Bucket.blob` differs from `Bucket.get_blob` as it doesn't retrieve
    # any content from Google Cloud Storage. As we don't need additional data,
    # using `Bucket.blob` is preferred here.
    blob = bucket.blob(name_source_blob)
    blob.download_to_filename(name_destination_file)
    print(f"Downloaded gs://{name_source_blob} to {name_destination_file}")


def gs_move_blob(bucket_name, name_blob_source, name_blob_destination):
    """Moves a blob from one bucket to another with a new name."""
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob_source = bucket.blob(name_blob_source)
    blob_destination = bucket.copy_blob(blob_source, bucket, name_blob_destination)
    bucket.delete_blob(name_blob_source)
    print(f"Blob {blob_source.name} moved to blob {blob_destination.name}")


def gs_stream_blob(bucket_name, name_blob_source):
    """Downloads a blob to a stream or other file-like object."""
    # The ID of your GCS bucket
    # bucket_name = "your-bucket-name"

    # The ID of your GCS object (blob)
    # name_blob_source = "storage-object-name"

    # The stream or file (file-like object) to which the blob will be written
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(name_blob_source)

    file_obj = BytesIO()
    blob.download_to_file(file_obj)
    file_obj.seek(0)
    return file_obj
