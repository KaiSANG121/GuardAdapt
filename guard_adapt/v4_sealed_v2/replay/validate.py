from . import raster

if __name__ == "__main__":
    raster.configure()
    from .check import main
    main()
