transx <- function(x, tcode, lag = NULL){
  # if(!is.matrix(x)) x<-as.matrix(x)
  # transform x series
  # -- tcodes:
  #       1 Level
  #       2 First Difference
  #       3 Second Difference
  #       4 Log-Level
  #       5 Log-First-Difference
  #       6 Log-Second-Difference
  #       7 Detrend Log Using Hamilton filter for Monthly data
  #       8 Detrend Log Using Hamilton filter for Quarterly data
  #       9 (1-L)/(1-L^12)
  #
  #       Translated from the Gauss procs of Stock&Watson(2005),'Implications of
  #       dynamic factor models for VAR analysis'
  #       Dimitris Korobilis, June 2007
  #       
  #       Translated from Matlab Code by Dimitris Korobilis to R
  #       Maximilian Böck, November 2019
  
  small   = 1e-06
  relvarm = .00000075
  relvarq = .000625
  
  # n <- nrow(x)
  # y <- matrix(NA,n,1)
  n <- length(x)
  y <- rep(NA, n)
  
  if(tcode==1){
    y<-x
  }else if(tcode==2){
    y[(lag+1):n] <- x[(lag+1):n] - x[1:(n-lag)]
  }else if(tcode==3){
    y[(lag*2+1):n] <- x[(lag*2+1):n] - 2*x[(lag+1):(n-lag)] + x[1:(n-lag*2)]
  }else if(tcode%in%c(4:9)){
    if(min(x) < small){
      y[1:n]<-NA
    }else{
      if(tcode==4) y[1:n] <- log(x)*100
      if(tcode==5) y[(lag+1):n] <- (log(x)[(lag+1):n]-log(x)[1:(n-lag)])*100
      if(tcode==6) y[(2*lag+1):n] <- (log(x[(lag*2+1):n]) - 2*log(x[(lag+1):(n-lag)]) + log(x[1:(n-lag*2)]))*100 #diff(log(x), differences=2)
      if(tcode==7) y[1:n,] <- print("Not implemented") #detrend(log(x),relvarm)[["xc"]]
      if(tcode==8) y[1:n,] <- print("Not implemented") #detrend(log(x),relvarq)[["xc"]]
      if(tcode==9) y[14:n] <- log(x)[14:n,]-log(x)[13:(n-1),]-log(x)[2:(n-12)]+log(x)[1:(n-13),]
    }
  }
  return(y)
}