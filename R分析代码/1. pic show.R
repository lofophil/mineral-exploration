setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

library(terra)
library(tidyverse)
data <- rast("D:\\mineral exploration\\01_data\\processed\\emit\\emit_rfl_244bands_60m.tif")

plot(data["648.64nm"])

